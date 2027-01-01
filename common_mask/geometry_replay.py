"""Native structure scores before and after excluding all sites near a check."""
from pathlib import Path
import argparse
import json
import numpy as np
from compare import HISTORICAL, NEW, FINAL, point, lots, weights, limits

def harmonic(a,b,c,d):
    return 200*a*c/np.maximum(1,a*d+c*b)


def per_panel(path,k):
    with np.load(path/f"{k}_geometry.npz") as src:
        a = src["native"]
        f = src["far"]
        lot = src["lot"]
    with np.load(path/f"{k}0.npz") as z:
        assert np.array_equal(lot,z["lot"])
        w,_ = weights(k,lots(lot,z["posneg"]),5000)
    complete = lots(lot,a)
    counts = (w @ complete.reshape(len(complete),-1)).reshape(len(w),*a.shape[1:]).astype("f8")
    t = [counts[...,j] for j in range(8)]
    stats = {}
    for key,vals in (("cldice",harmonic(*t[:4])),("bf1",harmonic(*t[4:]))):
        for i,distance in enumerate(("all","far")):
            stats[key+"_"+distance] = vals[:,:,:,i].mean(1)
    stats["r1_far"] = np.array([[[point(h)["r1"] for h in b] for b in f]]).mean(1)
    return stats


def report(data):
    t = {}
    for k,groups in data.items():
        t[k] = {mode:limits(v) for mode,v in zip(["direct","update","peer"],groups.T)}
        for j in range(1,groups.shape[1]):
            t[k][["","update_delta","peer_delta"][j]] = limits(groups[:,j]-groups[:,0])
    return t


def main():
    p=argparse.ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--historical",action="store_true")
    a=p.parse_args()
    raw = {k:per_panel(a.path,k) for k in (HISTORICAL if a.historical else NEW)}
    out = {k:report(v) for k,v in raw.items()}
    for k,sel in ([("earlier",HISTORICAL)] if a.historical else [("primary",FINAL),("all",NEW)]):
        out[k] = report({u:np.mean([raw[panel][u] for panel in sel],0) for u in raw[sel[0]]})
        for name,stats in out[k].items():
            print(k,name,*[round(k[0],3) for k in stats.values()])
    a.output.write_text(json.dumps(out,allow_nan=False,indent=1)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
