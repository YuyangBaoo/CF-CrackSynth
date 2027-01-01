"""Trace the two retained AfriCrack examples from the common-mask paper through the new rule."""
from pathlib import Path
import numpy as np
from paired_rule import at_level
from scipy.ndimage import label
from review_rule import N8
import csv,json,sys


def review(folder,file):
    rows=[]
    with np.load(file)as table:
        for kind,i,top,left,v,wr,hit in [("gain",173,98,212,510,1,0),("loss",128,172,158,444,0,10)]:
            with np.load(folder/f"ex_afri_{kind}.npz")as f:
                a,b=f["base"],f["update"]
                check=f["checked"].astype(bool)
                y=f["reference"].astype(bool)
                assert check.shape==y.shape==(640,640)
                cy=(2*np.arange(640)+1)*256//1280
                idx=cy[:,None]*256+cy[None,:]
                valid=np.bincount(idx[~check],minlength=256*256).reshape(256,256)>0
                assert valid.all()
                t=int(table["cut"][i,0,7])
                retained,obj,ok=at_level(a>=0,b,valid,t)
                old,nn=label(a>=0,N8)
                stats={}
                for key,g,j in [("base",a>=0,0),("update",b>=int(f["cutoff"]),4),("review",retained,7)]:
                    mask=g.ravel()[idx]&~check
                    lab,count=label(g,N8)
                    h=np.unique(lab.ravel()[idx[mask&y]])
                    tp=np.sum(mask&y);fp=np.sum(mask&~y);fn=np.sum(y&~check&~mask)
                    assert np.array_equal([count,count-len(h),tp,fp],table["sizes"][i,0,j,0].sum(0))
                    stats.update({key+"_dice":float(2*tp/(2*tp+fp+fn)),key+"_tp":int(tp),
                            key+"_fp":int(fp),key+"_fn":int(fn),key+"_n":count,key+"_false":count-len(h)})
                crop=np.s_[top:top+6,left:left+6]
                j=int(obj["groups"][top+2,left+2])-1
                assert j>=0
                comp=obj["groups"]==j+1
                assert comp.sum()==comp[crop].sum()
                assert np.all((obj["groups"][crop]>0)==comp[crop])
                mask=comp.ravel()[idx]&~check
                assert int((mask&y).sum())==hit
                assert int(obj["volume"][j])==v and obj["risk"][j]==bool(wr)
                assert ok[j]==(not wr)
                rows.append(dict(kind=kind,index=i,uid=str(f["uid"]),cutoff=t,number=j+1,
                     code=v,price=256*(1+wr),extra=wr,top=top,left=left,hit=hit,native=int(mask.sum()),
                     decoder=(a[crop]>=0).astype("u1").tolist(),candidate=comp[crop].astype("u1").tolist(),
                     accepted=int(ok[j]),**stats))
    return rows


if __name__=="__main__":
    a=review(Path(sys.argv[1]),Path(sys.argv[2]))
    Path(sys.argv[3]).write_text(json.dumps(a,indent=1)+"\n",encoding="utf8")
    for r in a:print(r["index"]+1,r["review_dice"],r["review_false"],r["code"]/512,r["hit"],r["native"])
