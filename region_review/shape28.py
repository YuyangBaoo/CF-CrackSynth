"""Recalculate first-draw native skeleton, boundary, and one-to-one trace diagnostics."""
from pathlib import Path
import argparse,json
import numpy as np
from results28 import TEST,NAMES,lots,point,means,resampling,summarize
from geometry_replay import harmonic

ORDER=[0,1,7]

def panel(data,k):
    with np.load(data/"geometry"/(k+".npz")) as f:
        native,contact,far,lot,op=(f[key] for key in ("native","contact","far","lot","operating"))
    with np.load(data/"data"/(k+"0.npz")) as f:
        assert np.array_equal(lot,f["lot"])
        assert np.array_equal(np.concatenate([contact[...,1:3],op],-1),
                              f["sizes"][:,:,ORDER,0].sum(-2))
        w,_=resampling(k,lots(lot,f["posneg"]),5000)
    def agg(x):
        v=lots(lot,x)
        return (w@v.reshape(len(v),-1)).reshape(len(w),*v.shape[1:]).astype("f8")
    stats={}
    ns=w@np.bincount(lot)
    ref,pred,no,tenth,half,matched=agg(contact).transpose(3,0,1,2)
    assert np.all(no<=tenth) and np.all(tenth<=half)
    assert np.all(matched<=ref) and np.all(matched+tenth<=pred)
    for key,x in dict(none=no,below10=tenth,below50=half,unmatched=pred-matched,total=pred).items():
        stats[key]=x.mean(1)/ns[:,None]
    stats["trace_recall"]=(100*matched/ref).mean(1)
    stats["trace_precision"]=(100*matched/np.maximum(1,pred)).mean(1)
    counts=agg(native)
    for key,j in (("cldice",0),("bf1",4)):
        v=harmonic(*(counts[...,u] for u in range(j,j+4))).mean(1)
        stats[key]=v[:,:,0]
        stats[key+"_far"]=v[:,:,1]
    stats["r1_far"]=np.array([[[point(h)["r1"]for h in row]for row in far]]).mean(1)
    return stats


def table(rows):
    return {k:dict(order=[NAMES[j] for j in ORDER],means=x[0].tolist(),
                   vs_decoder=summarize(x[:,2]-x[:,0]),vs_self=summarize(x[:,2]-x[:,1]))
            for k,x in rows.items()}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    out={k:panel(a.data,k)for k in TEST}
    for label,sites in (("primary",TEST[:2]),("all",TEST)):
        out[label]=means([out[k]for k in sites])
        for k,x in out[label].items():
            print(label,k,*np.round(x[0],4))
    a.output.write_text(json.dumps({k:table(v)for k,v in out.items()},allow_nan=False,indent=1)+"\n",encoding="utf8")
