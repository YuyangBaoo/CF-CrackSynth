"""Reproduce the complete-component swaps using the numerical records alone."""
from pathlib import Path
import argparse,json
import numpy as np
from results28 import TEST,HISTORICAL,NEW,OLD,lots,resampling,summarize,means


def compare(table,lot):
    i,s,r,v,ok,tp,fp=table.T
    assert np.all((v>=256)&(v<512)&(tp+fp>0)) and np.isin(ok,[0,1]).all()
    assert np.all(i>=0) and np.all(s>=0) and np.all(s<3)
    assert len(set(zip(i,s,r)))==len(i)
    values=np.column_stack([np.ones(len(v)),tp==0,tp,fp,10*tp<tp+fp])
    weights={"kept":ok,"removed":1-ok}
    for name,group in [("lot",lot[i]*3+s),("photo",i*3+s)]:
        pick=np.zeros(len(i))
        rnd=np.zeros(len(i))
        for idx in np.unique(group):
            ix=np.flatnonzero(group==idx)
            quota=ok[ix].sum()
            order=np.lexsort((r[ix],i[ix],-v[ix]))
            sel=ix[order[:quota]]
            pick[sel]=1
            rnd[ix]=quota/len(ix)
        for rule,prob in (("volume",pick),("random",rnd)):
            np.testing.assert_allclose(np.bincount(group,weights=prob),np.bincount(group,weights=ok),rtol=1.e-11,atol=1.e-8)
            weights[name+"_"+rule]=prob
            weights[name+"_"+rule+"_exclusive"]=prob*(1-ok)
            weights[name+"_kept_exclusive_"+rule]=ok*(1-prob)
    L=lot.max()+1
    def grouped(z):
        out=np.zeros((L,5),dtype="f8")
        np.add.at(out,lot[i],values*z[:,None])
        return out
    return {key:grouped(prob) for key,prob in weights.items()}


def panel(data,k):
    each=[]
    totals=[]
    nf=1 if k in HISTORICAL else 3
    for d in range(nf):
        with np.load(data/("dev" if k in OLD else "data")/f"{k}{d}.npz")as a:
            lot=a["lot"]
            if d==0:base=lot
            assert np.array_equal(base,lot)
            totals.append(lots(base,a["posneg"]))
            with np.load(data/"margins"/f"{k}{d}.npz")as f:
                np.testing.assert_array_equal(f["tally"],a["sizes"][:,:,7,0].sum(-2))
                each.append(compare(f["table"],lot))
    w,redo=resampling(k,np.column_stack(totals),5000)
    size=w@np.bincount(base)
    result=[]
    for h,pn in zip(each,totals):
        p,n=(w@pn).T
        stat={}
        for key,val in h.items():
            q,none,tp,fp,tenth=(w@val).T/3
            stat[key+"_regions"]=q/size
            stat[key+"_false"]=none/size
            stat[key+"_recall"]=tp/p*100
            stat[key+"_fpr"]=fp/n*100
            stat[key+"_below10"]=tenth/size
            stat[key+"_tp"]=tp/size
            stat[key+"_fp"]=fp/size
        for name in ("lot","photo"):
            for rule in ("volume","random"):
                for col in ("regions","false","recall","fpr","below10","tp","fp"):
                    val=stat["kept_"+col]-stat[f"{name}_{rule}_{col}"]
                    if col=="regions":assert np.max(np.abs(val))<1.e-8
                    stat[f"delta_{name}_{rule}_{col}"]=val
        result.append(stat)
    s={key:np.sum([v[key].sum(0)for v in each],0).tolist()for key in each[0]}
    return means(result),dict(photos=len(lot),fits_draws=nf*3,redraws=redo,
                  units=["records","no_hit","tp","fp","below10"],pooled=s)


def main(a):
    selected=OLD if a.old else TEST
    sets=([("historical",HISTORICAL),("previous",NEW[:3]),("previous_all",NEW)]
          if a.old else [("primary",TEST[:2]),("all",TEST)])
    raw={};rows={}
    for k in selected:raw[k],rows[k]=panel(a.data,k)
    for alias,sites in sets:
        raw[alias]=means([raw[k]for k in sites])
        rows[alias]=dict(members=sites)
        for code in ("kept_regions","removed_regions","delta_lot_volume_false",
                     "delta_lot_volume_recall","delta_lot_volume_fpr","lot_volume_exclusive_regions"):
            print(alias,code,np.round(summarize(raw[alias][code])[:3],7),flush=True)
    for k,x in raw.items():rows[k]["per_photo"]={key:summarize(v)for key,v in x.items()}
    a.output.write_text(json.dumps(rows,allow_nan=False,indent=1)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--old",action="store_true")
    main(p.parse_args())
