"""Recalculate paired effects from the released count tables. Requires only NumPy."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

HISTORICAL = ("afri","dense","fresh","pave")
NEW = ("airport","a12","xu","brazil")
FINAL = NEW[:3]
METRICS = (
    "r1","roc05","roc2","ap","p1",
    "recall","fpr","precision","dice","false","large","number","marked",
    "zero_recall","zero_fpr","zero_precision","zero_dice","zero_false","zero_large",
    "zero_number","zero_marked",
    "cap5_recall","cap5_false","cap5_fpr","cap6_recall","cap6_false","cap6_fpr",
    "equal_recall","equal_false","equal_fpr",
)
ENDPOINTS = ("r1","recall","fpr","false")


def weights(k, posneg, nboot):
    h = hashlib.sha256(("lots-v1|"+k+"|bootstrap").encode()).digest()[:16]
    g = np.random.Generator(np.random.PCG64(int.from_bytes(h,"big")))
    n = len(posneg)
    vals = g.multinomial(n,np.ones(n)/n,size=nboot)
    redo = 0
    while True:
        bad = (vals @ posneg == 0).any(1)
        if not bad.any():
            break
        redo += int(bad.sum())
        if redo >= max(1,nboot*5):
            raise ValueError("Insufficient class coverage")
        vals[bad] = g.multinomial(n,np.ones(n)/n,size=int(bad.sum()))
    return np.vstack((np.ones((1,n),dtype="i8"),vals)),redo


def lots(lot,v):
    a = np.zeros((int(lot.max())+1,)+v.shape[1:],v.dtype)
    np.add.at(a,lot,v)
    return a


def limits(v):
    x = np.asarray(v)
    if len(x) <= 1:
        return [float(x[0])]
    return [float(x[0]),*np.percentile(x[1:],[2.5,97.5]).tolist()]


def interpolate(h, weight, ratios):
    """Retain full score tie blocks. Include vertical ROC runs at the crossing."""
    keep = np.any(h>0,axis=(0,1))
    totals = np.cumsum(h[:,:,keep],axis=-1,dtype="i8")
    a,b = np.ascontiguousarray(totals.transpose(1,2,0))
    p,n = weight @ a[-1], weight @ b[-1]
    assert np.all(p>0) and np.all(n>0)
    def pick(v,ix):
        return np.einsum("ij,ij->i",v[ix],weight)
    rates = {}
    for key,den in ratios.items():
        lo,hi = np.full(len(weight),-1),np.full(len(weight),len(b)-1)
        while (hi-lo).max() > 1:
            mid = (lo+hi)//2
            lower = pick(b,np.maximum(mid,0))*den <= n
            lo = np.where(lower,mid,lo)
            hi = np.where(lower,hi,mid)
        x = pick(b,lo)*(lo>=0)
        y = pick(a,lo)*(lo>=0)
        after = pick(b,hi)
        assert np.all(after*den>n) and np.all(x*den<=n)
        hits = y + (pick(a,hi)-y)*((n/den-x)/(after-x))
        rates[key] = hits/p*100
        if key=="r1":
            rates["p1"] = hits/(hits+n/den)*100
    return rates


def point(h):
    t,f = h.cumsum(1)
    out = {"ap":float((h[0]*(t/np.maximum(1,t+f))).sum()/t[-1]*100)}
    for key,den in [("roc05",200),("r1",100),("roc2",50)]:
        tp = np.interp(f[-1]/den,np.r_[0,f],np.r_[0,t])
        out[key] = tp/t[-1]*100
        if key=="r1":
            out["p1"] = tp/(tp+f[-1]/den)*100
    return out


def keep_common(table,cap,field=1):
    """Rank by decreasing size band. Share the last tier proportionally."""
    count = table[...,field]
    greater = np.cumsum(count[...,::-1],-1)[...,::-1]-count
    used = np.where(greater+count<=cap[...,None],1.,
                    np.maximum(0,cap[...,None]-greater)/np.maximum(1,count))
    assert np.all((used>=0)&(used<=1))
    got = np.sum(table*used[...,None],-2)
    np.testing.assert_allclose(got[...,field],cap,atol=1.e-7,rtol=0)
    return got


def ratio(t,d):
    return np.divide(t,d,where=d>0,out=np.full(t.shape,np.nan))


def operational(size,w,counts):
    combined = size.sum(-2)
    positive,negative,photos = (w @ counts).T
    total = w @ combined.reshape(len(size),-1)
    num,false,tp,fp = total.reshape(len(w),2,4).transpose(2,0,1)
    large = w @ size[:,:,3:,1].sum(-1)
    p,n,q = [col[:,None] for col in (positive,negative,photos)]
    return dict(recall=tp*100/p, fpr=fp*100/n, precision=ratio(tp*100,tp+fp),
                dice=tp*200/(p+tp+fp),false=false/q,large=large/q,
                number=num/q,marked=(tp+fp)*100/(p+n))


def matched(a,w,counts,field,limit):
    common = a[...,field].sum(-1).min(1)
    p,n,q = (w @ counts).T
    cap = common if limit is None else np.minimum(common,limit*counts[:,2])
    selected = keep_common(a,np.repeat(cap[:,None],2,1),field)
    res = (w @ selected.reshape(len(a),-1)).reshape(len(w),2,4)
    return dict(recall=res[:,:,2]*100/p[:,None],false=res[:,:,1]/q[:,None],
                fpr=res[:,:,3]*100/n[:,None])


def comparisons(item,w):
    h = item["hist"]
    size = lots(item["lot"], item["sizes"])
    counts = lots(item["lot"],np.column_stack((item["posneg"],np.ones(len(item["lot"]),"i8"))))
    assert np.array_equal(h.sum(-1)[:,0,0],counts[:,:2])
    output = []
    for s in range(3):
        stack = []
        for a in (0,1):
            per_lot = h[:,s,a]
            m = point(per_lot.sum(0))
            z = interpolate(per_lot,w,dict(r1=100))
            np.testing.assert_allclose(z["r1"][0],m["r1"],atol=1e-9,rtol=0)
            np.testing.assert_allclose(z["p1"][0],m["p1"],atol=1e-9,rtol=0)
            stack.append({**{k:np.array([float(y)]) for k,y in m.items()},**z})
            np.testing.assert_array_equal(size[:,s,a,:,2:].sum(-2),per_lot[:,:,:32768].sum(2))
        values = {k:np.stack([r[k] for r in stack],1) for k in stack[0]}
        op = size[:,s][:,[0,2]]
        values.update(operational(op,w,counts))
        values.update({"zero_"+k:v for k,v in operational(size[:,s,:2],w,counts).items()})
        for tag,field,cap in (("cap5",1,5),("cap6",1,6),("equal",0,None)):
            values.update({tag+"_"+k:v for k,v in matched(op,w,counts,field,cap).items()})
        assert set(values)==set(METRICS)
        output.append(values)
    return output


def mean(records):
    return {k:np.stack([r[k] for r in records]).mean(0) for k in records[0]}


def report(values):
    result = {}
    for key in METRICS:
        p,q = values[key].T
        result[key] = [float(p[0]),float(q[0]),*limits(q-p)]
    return result


def review(path,panel,nboot):
    records = []
    w = None
    journal = {}
    details = []
    for d in range(1 if panel in HISTORICAL else 3):
        file = path / f"{panel}{d}.npz"
        with np.load(file) as pack:
            item = {k:pack[k] for k in pack.files}
        if w is None:
            lot = item["lot"]
            w,redo = weights(panel,lots(lot,item["posneg"]),nboot)
            journal.update(n=len(lot),lots=w.shape[1],redraws=redo)
        assert np.array_equal(lot,item["lot"])
        group = comparisons(item,w)
        records.append(group)
        details.append(dict(draw=d,sites=int(item["counts"].sum()),positive=int(item["positive"].sum()),
                            posneg=item["posneg"].sum(0).tolist(),mean=report(mean(group)),
                            fits=[report(v) for v in group]))
    journal["draws"] = details
    journal["fits"] = [report(mean([v[s] for v in records])) for s in range(3)]
    summary = mean([mean(v) for v in records])
    journal["summary"] = report(summary)
    return journal,summary,records


def combine(name,panels,run):
    avg = mean([run[k][1] for k in panels])
    loo = {k:report(mean([run[t][1] for t in panels if t!=k])) for k in panels}
    out = {"summary":report(avg),"omit":loo}
    out["fits"] = [report(mean([mean([a[s] for a in run[k][2]]) for k in panels])) for s in range(3)]
    out["draws"] = [report(mean([mean(run[k][2][d]) for k in panels])) for d in range(len(run[panels[0]][2]))]
    if len(avg["r1"])>1:
        out["joint"] = all(out["summary"][k][3] > 0 if k in ("recall","r1")
                           else out["summary"][k][4] < 0 for k in ENDPOINTS)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--replays",default=5000,type=int)
    parser.add_argument("--historical",action="store_true")
    args = parser.parse_args()
    panels = HISTORICAL if args.historical else NEW
    run = {}
    summary = {"nboot":args.replays}
    for key in panels:
        run[key] = review(args.path,key,args.replays)
        summary[key] = run[key][0]
        print(key,*[round(summary[key]["summary"][m][2],4) for m in ENDPOINTS],flush=True)
    for key,group in ([("earlier",HISTORICAL)] if args.historical else [("primary",FINAL),("all",NEW)]):
        summary[key] = combine(key,group,run)
        for m in ENDPOINTS:
            print(key,m,*np.round(summary[key]["summary"][m],5))
    args.output.write_text(json.dumps(summary,ensure_ascii=False,allow_nan=False,indent=1)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
