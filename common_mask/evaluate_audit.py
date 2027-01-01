"""Replay the signed errors, paired changes, component counts and screening diagnoses."""
import argparse
import json
from pathlib import Path
import numpy as np
from compare import HISTORICAL, NEW, FINAL, lots, weights, limits


def divide(total,scale):
    return total/(scale/10000.0)


def reduction(actual, estimated):
    """Columns are missed by control and update, in that order."""
    return actual[:, :, 0] - actual[:, :, 1], estimated[:, :, 0]-estimated[:, :, 1]


def direction(tp, fp):
    a,b = tp>0, fp<0
    return np.column_stack((a,b,a&b))


def detail(delta, area):
    return [int(x) for x in direction(delta,area-delta).sum(0)]


def audit(table,idx):
    # The measured sites never enter TP or FP.
    j = 1+idx
    pos,neg = table["posneg"].T
    total = pos+neg+table["counts"]
    c = table["sizes"][:,:,[0,j]].sum(-2)
    tp,fp = c[:,:,:,2],c[:,:,:,3]
    miss = pos[:,None,None]-tp
    marked = tp+fp
    est = table["audit"][:,:,idx]
    assert np.array_equal(marked,est[:,:,:2])
    pred = est[:,:,2:4]
    naive = est[:,:,4:6]
    change = np.diff(marked,axis=2)[:,:,0]
    hit,calc = reduction(miss,pred)
    false = np.diff(fp,axis=2)[:,:,0]
    assert np.array_equal(false,change-hit)
    np.testing.assert_allclose(change-calc,np.diff(est[:,:,6:],axis=2)[:,:,0],atol=1e-7,rtol=0)
    groups = table["lot"]
    full = lots(groups,total)
    # Equal lots and fits. Fixed denominator, including measured sites.
    def rate(v):
        return divide(lots(groups,v),full[:,None])
    err = {}
    for a,z in [("direct",pred),("reuse",naive)]:
        for i,k in enumerate(("base","update")):
            err[a+"_"+k] = rate(z[:,:,i]-miss[:,:,i])
        err[a+"_gain"] = rate(z[:,:,0]-z[:,:,1]-hit)
    err["positive_gain"] = rate(hit)
    err["false_change"] = rate(false)
    am = change.mean(1)
    gm = hit.mean(1)
    c0 = lots(groups,am)
    g0 = lots(groups,gm)
    g1 = lots(groups,calc.mean(1))
    valid = direction(g0,c0-g0)
    reported = direction(g1,c0-g1)
    def confusion(actual,news):
        return dict(both=int(np.sum(actual&news)), missed=int(np.sum(actual&~news)),
                    mistaken=int(np.sum(~actual&news)), neither=int(np.sum(~actual&~news)))
    obs = dict(images=len(groups), lots=len(full), sites=int(table["counts"].sum()),
               calls=int(table["positive"].sum()), n=detail(gm,am), grouped=detail(g0,c0),
               accuracy=[confusion(valid[:,i],reported[:,i]) for i in range(3)])
    vals = {}
    for key,array in err.items():
        vals[key+"_mean"] = array.mean(1)
        vals[key+"_mae"] = np.abs(array).mean(1)
    for prefix in ("base","update","gain"):
        key = "gain" if prefix=="gain" else prefix
        vals["mae_difference_"+prefix] = vals["reuse_"+key+"_mae"]-vals["direct_"+key+"_mae"]
    return obs,vals


def teachers(a):
    posneg = a["posneg"].sum(0)
    inside = a["teachers"].sum(0)
    local = a["within"].sum(0).mean(0)
    rates = local / inside[-1]
    return dict(counts=inside.tolist(), fractions=(100*inside/posneg).tolist(),
                contamination=(100*inside[:,0]/inside.sum(1)).tolist(),tp_fp=local.tolist(),
                scores=(rates*100).tolist(), all=posneg.tolist())


def replay(source,panel,n=5000):
    with np.load(source / (panel+"0.npz")) as packet:
        a = {v:packet[v] for v in packet.files if v!="hist"}
    w,_ = weights(panel,lots(a["lot"],a["posneg"]),n)
    out = {}
    if "teachers" in a:
        out["screen"] = teachers(a)
    runs = {}
    for idx,code in enumerate(["zero","peer"]):
        obs,vals = audit(a,idx)
        runs[code] = {k:w@v/w.shape[1] for k,v in vals.items()}
        obs.update({k:limits(v) for k,v in runs[code].items()})
        out[code] = obs
    return out,runs


def aggregate(records,selected):
    results = {}
    for rule in ("zero","peer"):
        items = [records[k][0][rule] for k in selected]
        means = [records[k][1][rule] for k in selected]
        totals = {k:np.sum([a[k] for a in items],0).tolist() for k in ("images","lots","sites","calls","n","grouped")}
        totals["accuracy"]=[{k:sum(a["accuracy"][i][k] for a in items) for k in items[0]["accuracy"][i]} for i in range(3)]
        totals.update({k:limits(np.mean([a[k] for a in means],0)) for k in means[0]})
        results[rule]=totals
    if "screen" in records[selected[0]][0]:
        x = [records[k][0]["screen"] for k in selected]
        results["screen"] = {k:np.mean([a[k] for a in x],0).tolist() for k in ("fractions","scores","contamination")}
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--historical",action="store_true")
    a = p.parse_args()
    records = {k:replay(a.path,k) for k in (HISTORICAL if a.historical else NEW)}
    output = {k:v[0] for k,v in records.items()}
    for key,group in ([("earlier",HISTORICAL)] if a.historical else [("primary",FINAL),("all",NEW)]):
        out = aggregate(records,group)
        output[key] = out
        print(key, "sites",out["peer"]["sites"], "calls",out["peer"]["calls"])
        for k in ("direct_update_mae","reuse_update_mae","direct_gain_mae","mae_difference_gain"):
            print(k,*np.round(out["peer"][k],4))
    a.output.write_text(json.dumps(output,indent=1,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
