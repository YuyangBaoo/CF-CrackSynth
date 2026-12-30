"""Illustration of an audit. Use CTCD, where the provider licenses
the original photographs and labels under CC BY 4.0. Reuse frozen predictions.
Selection, after the experiment, uses query counts only. Resolve tied counts
in ascending match / identifier order. Never select by recall or sign.
"""
from pathlib import Path
import sys
import numpy as np
from one_identity import load, save, digest
from rank_envelope import prefix, join, signature
from survey_run import roster, reach, grid_and_area, models, Disclose, output
from field_stats import arrayhash


def run(out,receipt):
    import anchors
    anchors.setup(0)
    d="tunnel"
    src,m,old,book=roster(d,receipt)
    record=load(src/"manifest.json")
    assert digest(src/"manifest.json")==m
    ids=record["ids"]
    folder=Path("sealed")/d
    rows=sorted((load(path)["comparisons"]["direct"]["with_probes"]["area"],path.parent.name)
                for path in folder.glob("*_*/result.json"))
    assert len(rows)==15
    rate,key=rows[7]
    chosen=load(folder/key/"result.json")
    grid,t=grid_and_area(src,m,d)
    assert len(ids)==len(t)==292 and np.all(t==1)
    assert chosen["panel"]["processed"]==arrayhash(grid)
    addr=reach(d,src,t)
    assert addr[1]==chosen["panel"]["sample"]
    weights=models(d,old,book,["union","direct"])
    checks=[addr[0]]
    for arm in ("direct","union"):
        k=key+"_"+arm
        _,base,meta=weights[k]
        raw=output(k,meta,base,grid)
        before=chosen["records"][k]
        assert arrayhash(raw)==before["scores"]
        x=prefix(raw,t,Disclose(src))
        assert signature(x.ids)==before["redacted_ids"] and signature(x.hits)==before["exposed"]
        checks.append(x)
    union=join(checks,int(t.sum()))
    assert len(union.ids)==rate
    counts=np.bincount(union.ids//65536,minlength=len(t))
    order=sorted(range(len(t)),key=lambda i:(counts[i],ids[i]))
    ix=order[(len(t)-1)//2]
    def mask(row):
        g=np.zeros(65536,dtype=bool)
        g[row.ids[row.ids//65536==ix]%65536]=True
        return g.reshape(256,256)
    view=mask(union)
    assert view.sum()==counts[ix]
    obj=np.load(src/"pos.npy",mmap_mode="r")[ix].astype(bool)
    rgb=np.load(src/"x.npy",mmap_mode="r")[ix]
    out=Path(out)
    out.mkdir(exist_ok=False)
    sample,direct,paired=map(mask,checks)
    assert np.array_equal(view,direct|paired|sample)
    with (out/"example.npz").open("xb")as fp:
        np.savez_compressed(fp,rgb=rgb,positive=obj,sample=sample,direct=direct,paired=paired,queried=view)
    row=dict(id=ids[ix],position=ix,match=key,plan=rate,ordered_counts=counts.tolist(),
             samples=int(sample.sum()),paired=int(paired.sum()),direct=int(direct.sum()),
             overlap=int((paired&direct).sum()),visible=int(view.sum()),
             seen_positive=int((view&obj).sum()),full_positive=int(obj.sum()))
    save(out/"example.json",row)
    print({k:v for k,v in row.items()if k!="ordered_counts"})

if __name__=="__main__":
    run(*sys.argv[1:])
