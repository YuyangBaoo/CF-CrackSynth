"""Secondary decomposition, added after the two-archive decision. Use the released counts only."""
import argparse,json
from pathlib import Path
import numpy as np
from results28 import NAMES,TEST,means,resampling,summarize,lots

# Indices of the four pairs at the same filtering rule.
PAIRS={"raw":(0,4),"uniform_0.5":(2,5),"uniform_1":(3,6),"dependent":(1,7)}
SIZES=(1,2,3,4,16,64)
METRICS="recall fpr false total tp_per_image fp_per_image".split()


def by_archive(data,k):
    meta=[]
    for d in range(3):
        with np.load(data/"data"/(k+str(d)+".npz")) as z:
            if not d:lid=z["lot"]
            else:assert np.array_equal(lid,z["lot"])
            assert tuple(z["names"])==NAMES
            meta.append((lots(lid,z["posneg"]),lots(lid,z["sizes"][:,:,:,0])))
    w,r=resampling(k,np.concatenate([f[0]for f in meta],1),5000)
    nh=w@np.bincount(lid)
    out=[]
    for total,a in meta:
        p,n=(w@total).T
        # axes are fit, policy, size tier, counts.
        for q in a.transpose(1,0,2,3,4):
            # Use all, >=2, >=3, >=4, >=16 and >=64 grid cells.
            agg=np.cumsum(q[:,:,::-1,:],2)[:,:,::-1,:]
            ss=(w@agg.reshape(len(agg),-1)).reshape(len(w),8,6,4)
            count,false,tp,fp=ss.transpose(3,0,1,2)
            matrix=np.stack([100*tp/p[:,None,None],100*fp/n[:,None,None],false/nh[:,None,None],
                             count/nh[:,None,None],tp/nh[:,None,None],fp/nh[:,None,None]],-1)
            row={}
            for mode,(i,j) in PAIRS.items():
                row["pair/"+mode]=matrix[:,j,0]-matrix[:,i,0]
            best=matrix[:,:4,0].min(axis=1)
            best[:,0]=matrix[:,:4,0,0].max(axis=1)
            best[:,4]=matrix[:,:4,0,4].max(axis=1)
            row["best_each_metric"]=matrix[:,7,0]-best
            for i,t in enumerate(SIZES):
                row["direct_area_at_least/"+str(t)]=matrix[:,0,i]
                row["same_area_filter/"+str(t)]=matrix[:,7,i]-matrix[:,0,i]
            row["review"]=matrix[:,7,0]
            out.append(row)
    return means(out)


def display(cases,base):
    out={}
    for k,q in cases.items():
        a=out[k]={}
        for item,val in q.items():
            a[item]={m:summarize(x)for m,x in zip(METRICS,val.T)}
        for i in (0,1,2,3):
            for var in METRICS[:3]:
                if i in (0,1):
                    x=a["same_area_filter/1"if not i else "pair/dependent"][var]
                    y=base[k]["changes"][NAMES[i]][var]
                    np.testing.assert_allclose(x,y,atol=1.e-9,rtol=0)
                # Published numeric means for all paired arms.
                key=next(name for name,(lo,hi) in PAIRS.items()if lo==i)
                l,h=PAIRS[key]
                x=base[k]["values"]
                goal=x[NAMES[h]][var]-x[NAMES[l]][var]
                assert abs(a["pair/"+key][var][0]-goal)<1.e-9
        print(k)
        for item in list(q)[:5]:
            print(item,*[round(a[item][s][0],6)for s in METRICS[:3]])
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("primary_results",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    q={k:by_archive(a.data,k)for k in TEST}
    q["primary"]=means([q[k]for k in TEST[:2]])
    q["all"]=means([q[k]for k in TEST])
    result=display(q,json.loads(a.primary_results.read_bytes())["basic"])
    a.output.write_text(json.dumps(result,allow_nan=False,indent=1)+"\n",encoding="utf8")
