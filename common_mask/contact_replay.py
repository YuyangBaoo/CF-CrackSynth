"""Replay the additional contact diagnostics without images or prediction masks."""
import json
import argparse
from pathlib import Path
import numpy as np
from compare import HISTORICAL, NEW, FINAL, lots, weights, limits, mean, report


def one(path,k):
    with np.load(path/f"{k}_contact.npz") as v:
        x = v["contact"]
    with np.load(path/f"{k}0.npz") as a:
        lot = a["lot"]
        w,_ = weights(k,lots(lot,a["posneg"]),5000)
        assert np.array_equal(a["sizes"][...,:2].sum(-2),x[...,1:3])
    ns = w@np.bincount(lot)
    grouped = lots(lot,x)
    counts = (w@grouped.reshape(len(grouped),-1)).reshape(len(w),3,3,6)
    ref,pred,no,tenth,half,match = counts.transpose(3,0,1,2)
    assert np.all(ref>0) and np.all(pred>0)
    assert np.all(no<=tenth) and np.all(tenth<=half)
    assert np.all(match<=ref) and np.all(match+tenth<=pred)
    z = {"none":no,"below10":tenth,"below50":half,"unmatched":pred-match,"total":pred}
    stats = {key:a.mean(1)/ns[:,None] for key,a in z.items()}
    stats["trace_recall"] = (100*match/ref).mean(1)
    stats["trace_precision"] = (100*match/pred).mean(1)
    return stats


def summary(metrics):
    out = {}
    for key,val in metrics.items():
        a,b,c = val.T
        out[key] = {"means":val[0].tolist(),"zero":limits(b-a),"peer":limits(c-a)}
    return out


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--historical",action="store_true")
    a = p.parse_args()
    surveys = HISTORICAL if a.historical else NEW
    v = {k:one(a.path,k) for k in surveys}
    for label,selected in ([("earlier",HISTORICAL)] if a.historical else [("primary",FINAL),("all",NEW)]):
        v[label] = mean([v[k] for k in selected])
        for key,x in v[label].items():
            print(label,key,*np.round(x[0],5))
    a.output.write_text(json.dumps({k:summary(vv) for k,vv in v.items()},indent=1,allow_nan=False)+"\n",encoding="utf8")
