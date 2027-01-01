"""Check all counts and report performance in the strata formed by the original screens."""
from pathlib import Path
import argparse,json
import numpy as np
from results28 import TEST,lots,resampling,summarize,means

ARM=("prior","decoder","self","update","review")
N=np.arange(32)
V=np.array([int(x).bit_count()for x in N])


def stratum(pool,lot,eligible,k,nboot):
    observed=pool[...,eligible].sum(-1)
    z=lots(lot,observed)
    totals=z[:,0,0]
    if np.any(totals.sum(0)==0):
        return None,dict(classes=totals.sum(0).tolist(),missing=True)
    w,d=resampling(k,totals,nboot)
    y=(w@z.reshape(len(z),-1)).reshape(len(w),*z.shape[1:])
    p,a=y[:,0,0].T
    true,false=y[:,:,1:].transpose(3,0,1,2)
    per_image=(w@np.bincount(lot))[:,None]
    r=dict(recall=100*true.mean(1)/p[:,None],fpr=100*false.mean(1)/a[:,None],
           tp=true.mean(1)/per_image,fp=false.mean(1)/per_image)
    return r,dict(classes=totals.sum(0).tolist(),redraws=d)


def summary(stat):
    out={}
    for m,y in stat.items():
        out[m]={a:summarize(y[:,j]) for j,a in enumerate(ARM)}
        for i in (0,1,2,3):
            out[m]["vs_"+ARM[i]]=summarize(y[:,-1]-y[:,i])
    return out


def survey(root,k):
    with np.load(root/"overlap"/(k+".npz"))as f:
        lot=f["lot"];data=f["pool"];sample=f["checks"];teachers=f["teachers"]
    checks=sample.sum(-1)
    votes=sample.sum(0)
    with np.load(root/"data"/(k+"0.npz")) as f:
        assert np.array_equal(f["lot"],lot)
        assert np.array_equal(f["counts"],checks.sum(1))
        assert np.array_equal(f["positive"],checks[:,0])
        pn=f["posneg"]
        np.testing.assert_array_equal(data[:,:,0].sum(-1),np.repeat(pn[:,None,:],3,axis=1))
        y=f["sizes"][:,:,[0,1,4,7],0].sum(-2)
        np.testing.assert_array_equal(data[:,:,2:].sum(-1),y[...,2:])
    assert (data>=0).all() and np.all(data[:,:,1:]<=data[:,:,:1])
    pool=data[...,:32]+data[...,32:]
    bytruth=pool[:,0,0].sum(0)
    rec=dict(unchecked=pn.sum(0).tolist(),checks=checks.sum(0).tolist(),
             unanimous_checks=votes[:,31].tolist(),panels={})
    out={}
    for key,eligible in ([(f"votes{j}",V==j)for j in range(6)]+[(t,N&(1<<j)>0)for j,t in enumerate(teachers)]
                         +[("far",V==5),("near",V==5),("other",V<5),("overall",V>=0)]):
        sub=data[...,32:] if key=="far" else data[...,:32] if key=="near" else pool
        nboot=5000 if key in ("votes5","far","near","other","overall") else 0
        stats,row=stratum(sub,lot,eligible,k,nboot)
        num,den=row["classes"]
        if key not in ("near","far"):
            assert [num,den]==bytruth[:,eligible].sum(1).tolist()
        row["pct_cracks"]=100*num/rec["unchecked"][0]
        row["pct_background"]=100*den/rec["unchecked"][1]
        if stats:
            out[key]=stats
            row.update(summary(stats))
        rec["panels"][key]=row
    return out,rec


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    rows={};raw={}
    for k in TEST:raw[k],rows[k]=survey(a.data,k)
    out=rows["primary"]={}
    for name in rows["seg"]["panels"]:
        if all(name in raw[k]for k in TEST[:2]):
            out[name]=summary(means([raw[k][name]for k in TEST[:2]]))
            for m in ("pct_cracks","pct_background"):
                out[name][m]=float(np.mean([rows[k]["panels"][name][m] for k in TEST[:2]]))
            if name in ("votes5","far","other","overall"):
                print(name,out[name]["pct_cracks"])
                for m in ("recall","fpr"):
                    print(m,*[round(out[name][m][j][0],5)for j in ARM],np.round(out[name][m]["vs_decoder"][:3],5))
    a.output.write_text(json.dumps(rows,allow_nan=False,indent=1)+"\n",encoding="utf8")
