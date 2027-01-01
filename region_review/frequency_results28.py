"""Recompute the matched source-refit comparisons with all point assignments left in SAM."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from results28 import TEST,point,interpolate,lots,means,resampling,summarize,TARGETS,ratio,paired_summary


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root):
    info=read(root/"frequency_maps28_seal.json")
    header=read(root/"frequency_review28_seal.json")
    assert sha(root/"predictions28_seal.json")==info["inputs"]
    assert sha(root/"frequency_maps28_seal.json")==header["predictions"]
    for k in TEST:
        assert sha(root/"num28/frequency"/(k+"_pre.npz"))==header["cutoffs"][k]
    for p,h in info["fits"].items():
        assert sha(root/"num28"/p)==h
        if p.endswith(".json"):
            meta=read(root/"num28"/p)
            assert meta["steps"]==len(meta["loss"])==2300 and meta["parameters"]==5917
            assert np.isfinite(meta["loss"]).all()


def stats(hist,sizes,w,totals):
    n,p,b=(w@totals).T
    number,none,tp,fp=(w@sizes[:,0].sum(-2)).T
    _,zero,zt,zf=(w[:1]@sizes[:,1].sum(-2)).T
    assert np.array_equal(hist[:,:,:32768].sum(-1),sizes[:,1,:,2:].sum(-2))
    assert np.array_equal(hist.sum(-1),totals[:,1:])
    c=point(hist.sum(0))
    v=interpolate(hist,w,{"r1":100})
    assert abs(c["r1"]-v["r1"][0])<1e-7
    return dict(**v,ap=np.array([c["ap"]]),recall=100*tp/p,fpr=100*fp/b,false=none/n,
           dice=200*tp/(p+tp+fp),precision=ratio(tp*100,tp+fp),number=number/n,
           zero_false=zero/n[0],zero_recall=zt*100/p[0],zero_fpr=zf*100/b[0])


def panel(data,k):
    with np.load(data/"data"/f"{k}0.npz")as f,np.load(data/"frequency"/(k+".npz"))as z:
        lot=f["lot"]
        assert np.array_equal(lot,z["lot"])
        with np.load(data/"frequency"/(k+"_pre.npz"))as c:
            for key in c.files:np.testing.assert_array_equal(z[key],c[key])
        assert np.array_equal(z["marked"],z["sizes"][:,:,0,:,2:].sum((-2,-1)))
        totals=lots(lot,np.column_stack([np.ones(len(lot),dtype="i8"),f["posneg"]]))
        w,_=resampling(k,totals[:,1:],5000)
        arms=[]
        for h,s in ((z["hist"],z["sizes"]),(f["hist"][:, :,7],f["sizes"][:, :,7])):
            counts=lots(lot,s)
            arms.append([stats(h[:,i],counts[:,i],w,totals) for i in range(3)])
    return arms


def report(rows):
    x,y=map(means,rows)
    return dict(fraction={k:float(v[0])for k,v in x.items()},
                assigned={k:float(v[0])for k,v in y.items()},
                precision_undefined_replicates=int(np.isnan(y["precision"]-x["precision"]).sum()),
                changes={k:paired_summary(k,v-x[k])for k,v in y.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    verify(a.data.parent)
    panels={k:panel(a.data,k) for k in TEST}
    panels["primary"]=[[means([panels[k][i][j]for k in TEST[:2]])for j in range(3)]for i in (0,1)]
    out={k:dict(**report(arms),fits=[report([[x],[y]])for x,y in zip(*arms)])for k,arms in panels.items()}
    for k,entry in out.items():
        print(k,*[np.round(entry["changes"][m][:3],6)for m in TARGETS])
    a.output.write_text(json.dumps(out,allow_nan=False,indent=1)+"\n",encoding="utf8")
