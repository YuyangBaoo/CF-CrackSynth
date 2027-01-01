"""Recalculate peer thresholds under the two annotation policies or regroup intact operating lots."""
from pathlib import Path
import argparse
import json
import numpy as np
from compare import weights, lots, comparisons, mean, report, NEW, FINAL


def coarse(path,k):
    records = json.loads((path/(k+"_index.json")).read_bytes())["rows"]
    def broader(s):
        group = s["group"]
        if k=="airport":
            return next(root for root in ("DSC","Jamestown","Jasper","Rockwood") if group.startswith(root))
        if k=="a12":
            return group.split("_")[0]
        if k=="xu":
            return int(group.split("-")[-1])//4
        return group
    old = np.array([r["lot"] for r in records])
    _,ix = np.unique([broader(s) for s in records],return_inverse=True)
    by = []
    for i in range(max(old)+1):
        single, = np.unique(ix[old==i])
        by.append(single)
    return np.array(by)


def load(path,k,d,mode):
    with np.load(path/(k+str(d)+".npz")) as src:
        z = {key:src[key] for key in ("hist","sizes","lot","posneg","cut")}
    if mode=="coarse":
        big = coarse(path,k)
        z["lot"] = big[z["lot"]]
        z["hist"] = lots(big,z["hist"])
    if mode in ("swap","drop") and k in ("a12","brazil"):
        with np.load(path/f"{k}{d}_{mode}.npz") as info:
            ix = info["keep"]
            who = info["changed"]
            z["lot"] = z["lot"][ix]
            sel = np.isin(z["lot"],who)
            z["hist"][who] = info["hist"]
            for key in ("sizes","posneg","cut"):
                z[key] = z[key][ix]
                z[key][sel] = info[key]
    return z


def replay(path,k,mode):
    pool, n, size, redo = [],[],[],[]
    for d in range(3):
        z = load(path,k,d,mode)
        totals = lots(z["lot"],z["posneg"])
        w,r = weights(k,totals,5000 if mode=="coarse" else 0)
        n.append(len(z["lot"]))
        size.append(len(totals))
        redo.append(r)
        pool.append(mean(comparisons(z,w)))
    assert len(set(n))==len(set(size))==1
    if len(set(redo))!=1:
        raise ValueError("Resampling requires jointly eligible draws")
    return mean(pool),dict(photographs=n[0],lots=size[0],redrawn=redo[0])


def evaluate(path):
    data = {}
    baseline = {}
    for mode in ("coarse","swap","drop"):
        result = {}
        summaries = {}
        for k in NEW:
            if mode=="drop" and k not in ("a12","brazil"):
                result[k],meta = baseline[k]
            else:
                result[k],meta = replay(path,k,mode)
                if mode=="swap":
                    baseline[k] = result[k],meta
            summaries[k] = {**meta,"estimates":report(result[k])}
        for key,panels in (("primary",FINAL),("all",NEW)):
            totals = report(mean([result[k] for k in panels]))
            summaries[key] = totals
            print(mode,key,*(round(totals[m][2],4) for m in ["r1","recall","fpr","false"]))
        data[mode] = summaries
    return data


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(evaluate(a.path),indent=1,allow_nan=False)+"\n",encoding="utf8")
