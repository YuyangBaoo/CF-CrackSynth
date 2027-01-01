"""Reconstruct gain, false-pixel difference and decision errors from individual withdrawals."""
from pathlib import Path
import argparse,json
import numpy as np
from results28 import TEST,OLD,HISTORICAL,NEW,lots,resampling,summarize,means


def validate(path,key,record):
    with np.load(path/"audit"/(key+".npz")) as f:
        x={k:f[k]for k in f.files}
    v=record
    i=v["positive"]
    assert np.array_equal(i,x["positive"])
    p=x["prob"]
    assert len(p)==int(i.sum())and np.all((p>0)&(p<=.800001))
    ids=np.repeat(np.arange(len(i)),i)
    weights=(1-p)/p
    for mask,cl in (("withheld","miss"),("reuse","biased")):
        assert x[mask].shape==(len(ids),3,3) and np.isin(x[mask],(0,1)).all()
        est=np.zeros(x[cl].shape)
        np.add.at(est,ids,(1-x[mask])*weights[:,None,None])
        np.testing.assert_allclose(est,x[cl],rtol=1.e-11,atol=1.e-6)
        assert np.all(x[cl]>=0)
    mat=v["sizes"][:,:,[0,1,7],0].sum(-2)
    observed=v["marked"][:,:,[0,1,7]]
    assert np.array_equal(mat[...,2:].sum(3),observed)
    extra=v["exposure"]
    for j in (0,1):
        assert np.array_equal(extra[:,:,j*2],mat[:,:,j+1,0])
        assert np.all(mat[:,:,j+1,1]-mat[:,:,0,1]<=extra[:,:,2*j+1])
        assert np.all(extra[:,:,2*j+1]<=mat[:,:,j+1,0])
    future=v["posneg"][:,0,None,None]-mat[...,2]
    diff=observed[:,:,2,None]-observed[:,:,:2]
    gain=future[:,:,:2]-future[:,:,2,None]
    background=mat[:,:,2,3,None]-mat[:,:,:2,3]
    assert np.array_equal(diff-gain,background)
    return x,observed,future


def survey(data,key):
    f=data/("dev" if key in OLD else "data")/(key+"0.npz")
    with np.load(f) as a:
        rec={k:a[k]for k in a.files if k!="hist"}
    lot=rec["lot"];tot=rec["posneg"].sum(1)+rec["counts"]
    x,area,obs=validate(data,key,rec)
    w,_=resampling(key,lots(lot,rec["posneg"]),5000)
    results=dict(checked=int(rec["counts"].sum()),positive=int(rec["positive"].sum()),n=len(tot),
                 lots=len(w[0]),expanded=len(x["extra"]),**dict(zip(x["counters"].tolist(),x["tally"].tolist())))
    reports={}
    def err(name,v):
        e=lots(lot,v)/lots(lot,tot[:,None])*10000
        reports[name+"_signed"]=w@e.mean(1)/w.shape[1]
        reports[name+"_mae"]=w@np.abs(e).mean(1)/w.shape[1]
    for j,alias in enumerate(("decoder","self","review")):
        err(alias+"_withdraw",x["miss"][:,:,j]-obs[:,:,j])
        err(alias+"_reuse",x["biased"][:,:,j]-obs[:,:,j])
        reports[alias+"_benefit"]=reports[alias+"_reuse_mae"]-reports[alias+"_withdraw_mae"]
    for j,alias in enumerate(("decoder","self")):
        actual=obs[:,:,j]-obs[:,:,2]
        est=x["miss"][:,:,j]-x["miss"][:,:,2]
        naive=x["biased"][:,:,j]-x["biased"][:,:,2]
        price=area[:,:,2]-area[:,:,j]
        err(alias+"_gain",actual)
        err(alias+"_false",price-actual)
        err(alias+"_gain_withdraw",est-actual)
        err(alias+"_gain_reuse",naive-actual)
        reports[alias+"_gain_benefit"]=reports[alias+"_gain_reuse_mae"]-reports[alias+"_gain_withdraw_mae"]
        # Calculate signs directly at the level used in a decision, after averaging fits.
        def conf(g,h,a):
            real=g>np.maximum(0,a)
            guess=h>np.maximum(0,a)
            return [int(np.sum(real&guess)),int(np.sum(real&~guess)),
                    int(np.sum(~real&guess)),int(np.sum(~real&~guess))]
        triplet=[v.mean(1)for v in (actual,est,price)]
        results[alias+"_image"]=conf(*triplet)
        results[alias+"_lot"]=conf(*(lots(lot,v)for v in triplet))
    return results,reports


def display(results,panels):
    q=[results[k]for k in panels]
    entries={k:np.sum([p[0].get(k,0)for p in q],axis=0).tolist()for k in set().union(*[p[0] for p in q])}
    raw=means([p[1]for p in q])
    entries.update({k:summarize(v)for k,v in raw.items()})
    return entries


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--old",action="store_true")
    a=p.parse_args()
    groups=([("historical",HISTORICAL),("previous",NEW[:3]),("previous_all",NEW)]
        if a.old else [("primary",TEST[:2]),("all",TEST)])
    packets={k:survey(a.data,k)for k in (OLD if a.old else TEST)}
    out={k:display(packets,[k])for k in packets}
    for name,panels in groups:
        v=out[name]=display(packets,panels)
        print(name,v["checked"],v["positive"],v["expanded"],v["decoder_lot"],v["self_lot"])
        for item in ("review_withdraw_mae","review_reuse_mae","decoder_gain_withdraw_mae","decoder_gain_reuse_mae"):
            print(item,*np.round(v[item][:3],5))
    a.output.write_text(json.dumps(out,sort_keys=True,indent=1,allow_nan=False)+"\n",encoding="utf8")
