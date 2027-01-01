"""Independent count, audit and cutoff checks using only NumPy and numeric traces."""
from pathlib import Path
from hashlib import sha256
import json
import argparse
import numpy as np
from compare import HISTORICAL, NEW, lots

def verify(path,k,d):
    root = path/f"{k}{d}"
    with np.load(Path(str(root)+".npz")) as f, np.load(Path(str(root)+"_trace.npz")) as b:
        groups = f["lot"]
        cuts = f["cut"]
        counts = f["counts"]
        positive = f["positive"]
        pos, neg = f["posneg"].T
        size = f["sizes"]
        assert groups.shape==positive.shape==counts.shape==pos.shape==neg.shape
        assert (counts>=positive).all() and (positive>=0).all()
        assert np.all(pos>=0) and np.all(neg>=0)
        num,false,tp,fp = size.sum(-2).transpose(3,0,1,2)
        assert (false<=num).all() and ((num-false)<=tp).all() and (false<=fp).all()
        assert np.all(tp<=pos[:,None,None]) and np.all(fp<=neg[:,None,None])
        marks = tp+fp
        # Recalculate targets on peers directly from independent reference counts.
        trace = b["trace"]
        target,below,above,code = trace.transpose(2,0,1)
        bb = marks[...,0]
        group_n = np.bincount(groups)
        for i in range(len(groups)):
            own = groups[i]
            if group_n[own]==1:
                assert np.all(trace[i]==-1) and np.all(cuts[i]==0)
                continue
            rest = np.arange(len(groups))[groups==own]
            a = bb[rest[rest!=i]].sum(0)
            assert np.array_equal(target[i],a)
            for s,v in enumerate(a):
                if not v:
                    assert cuts[i,s]==32768 and below[i,s]==above[i,s]==0
                    continue
                lo,hi = below[i,s],above[i,s]
                assert 0<=lo<v<=hi
                expect = code[i,s] + int(v-lo<=hi-v)
                assert cuts[i,s]==expect
        # Each zero threshold row must equal the matching score histogram.
        h = f["hist"]
        assert (h>=0).all()
        totals = lots(groups,f["posneg"])[:,None,None,:]
        assert np.all(h.sum(-1)==totals)
        assert np.all(h[...,:32768].sum(-1)==lots(groups,np.stack((tp[:,:,:2],fp[:,:,:2]),-1)))
        info = dict(photos=len(groups),draw=d,sites=int(counts.sum()),positive=int(positive.sum()))
        if k in NEW:
            entries = json.loads((path/f"{k}_index.json").read_bytes())["rows"]
            assert np.array_equal([x["lot"] for x in entries],groups)
            assert np.array_equal([x["w"]*x["h"] for x in entries],pos+neg+counts)
            name = path/"assessments"/k/f"d{d}.npz"
            manifest = json.loads((path/"assessments_seal.json").read_bytes())
            assert sha256(name.read_bytes()).hexdigest()==manifest["output"][k+f"/d{d}.npz"]
            with np.load(name) as pre:
                for key in pre.files:
                    assert np.array_equal(pre[key],f[key])
        if d==0:
            probs = b["prob"]
            assert np.all((probs>0)&(probs<=0.800001)) and len(probs)==info["positive"]
            carrier = np.repeat(np.arange(len(groups)),positive)
            mult = (1-probs)/probs
            obs = f["audit"]
            reused = b["reused"]
            withdrawn = b["removed"]
            assert withdrawn.shape==reused.shape==(len(probs),3,2)
            subtotal = np.bincount(carrier,weights=mult,minlength=len(groups))
            for idx,upd in enumerate((1,2)):
                threshold = np.zeros((len(groups),3,2),dtype="i4")
                if idx:
                    threshold[:,:,1] = cuts
                def misses(code):
                    raw = (code<threshold[carrier])*mult[:,None,None]
                    values = np.zeros(threshold.shape,float)
                    np.add.at(values,carrier,raw)
                    return values
                deleted = misses(withdrawn)
                orig = misses(reused)
                q = marks[:,:,[0,upd]]
                delta = np.concatenate([q,deleted,orig,q+deleted-subtotal[:,None,None]],axis=-1)
                np.testing.assert_allclose(delta,obs[:,:,idx],atol=1.e-6,rtol=1.e-12)
                left = fp[:,:,upd]-fp[:,:,0]
                right = (q[:,:,1]-q[:,:,0])-(tp[:,:,upd]-tp[:,:,0])
                np.testing.assert_array_equal(left,right)
    return info


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--historical",action="store_true")
    a = p.parse_args()
    for k in HISTORICAL if a.historical else NEW:
        for d in range(1 if a.historical else 3):
            print(k,verify(a.path,k,d),flush=True)
