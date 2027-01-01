"""All effects are reported as review minus comparator. No trained software is needed."""
import argparse
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"common_mask"))
from compare import point,interpolate,lots,matched,ratio
from compare import HISTORICAL,NEW

OLD=HISTORICAL+NEW
TEST=("seg","liu","laser")
NAMES=("decoder","self","low_decoder","high_decoder","update","low_update","high_update","review")
TARGETS=("r1","recall","fpr","false")
EXTRA=("ap","roc05","roc2","zero_recall","zero_fpr","zero_false","zero_precision","zero_dice")


def resampling(key,totals,n):
    import hashlib
    digest=hashlib.sha256(("lots-v1|"+key+"|bootstrap").encode()).digest()[:16]
    rng=np.random.Generator(np.random.PCG64(int.from_bytes(digest,"big")))
    L=len(totals)
    if not np.all(totals.sum(0)>0):
        raise ValueError(f"missing class, no test for {key}")
    b=rng.multinomial(L,np.ones(L)/L,size=n)
    count=0
    while True:
        missing=(b@totals==0).any(1)
        if not np.any(missing):break
        count+=int(missing.sum())
        if count>max(100,20*n):raise ValueError("empty resampling support")
        b[missing]=rng.multinomial(L,np.ones(L)/L,size=int(missing.sum()))
    return np.vstack([np.ones((1,L),dtype="i8"),b]),count


def summarize(x):
    if len(x)==1:return [float(x[0])]
    return [float(x[0]),*np.percentile(x[1:],[1.25,98.75,2.5,97.5]).tolist()]


def paired_summary(key,x):
    if np.isfinite(x).all():return summarize(x)
    # Precision is undefined on an empty predicted mask. The four decision
    # endpoints must remain finite in every replicate. Never discard a draw.
    assert key=="precision" and np.isfinite(x[0]) and not np.isinf(x).any()
    return [float(x[0]),None,None,None,None]


def means(stuff):
    return {key:np.mean([v[key]for v in stuff],0) for key in stuff[0]}


def evaluate(size,zero,hist,counts,w):
    pos,neg,photos=(w@counts).T
    p=pos[:,None];n=neg[:,None];r=photos[:,None]
    def op(q):
        tbl=q.sum(-2)
        number,false,tp,fp=(w@tbl.reshape(len(tbl),-1)).reshape(len(w),8,4).transpose(2,0,1)
        return dict(recall=100*tp/p,fpr=100*fp/n,precision=ratio(tp*100,tp+fp),dice=200*tp/(p+tp+fp),
                    false=false/r,large=(w@q[:,:,3:,1].sum(2))/r,number=number/r,marked=100*(tp+fp)/(p+n))
    m=op(size)
    restricted=op(zero)
    for k in ("recall","fpr","false","precision","dice"):
        m["zero_"+k]=restricted[k][:1]
    taps=[]
    for j in range(8):
        a=hist[:,j]
        assert np.array_equal(a.sum(-1),counts[:,:2])
        assert np.array_equal(zero[:,j,:,2:].sum(1),a[:,:,:32768].sum(-1))
        curves=point(a.sum(0,dtype="i8"))
        critical=interpolate(a,w,{"r1":100})
        for key in ("r1","p1"):
            assert abs(curves[key]-critical[key][0])<=1.e-8
        taps.append({**{k:np.array([v]) for k,v in curves.items()},**critical})
    m.update({key:np.stack([a[key] for a in taps],1)for key in taps[0]})
    for j in (0,1):
        pair=size[:,[j,7]]
        for key,field,b in [("equal",0,None),("cap5",1,5),("cap6",1,6)]:
            for code,z in matched(pair,w,counts,field,b).items():
                m[f"pair{j}_{key}_{code}"]=z
    return m


def report(r):
    vals={name:{key:float(v[0,i])for key,v in r.items()if not key.startswith("pair")}
          for i,name in enumerate(NAMES)}
    diff={}
    for i,name in enumerate(NAMES[:-1]):
        part={key:paired_summary(key,x[:,-1]-x[:,i])for key,x in r.items() if not key.startswith("pair")}
        prefix=f"pair{i}_"
        for key,x in r.items():
            if key.startswith(prefix):
                part[key[len(prefix):]]=[*x[0].tolist(),*summarize(x[:,1]-x[:,0])]
        diff[name]=part
    result=dict(values=vals,changes=diff)
    undef={name:int(np.isnan(r["precision"][:,i]-r["precision"][:,-1]).sum())
           for i,name in enumerate(NAMES[:-1])}
    if any(undef.values()):result["precision_undefined_replicates"]=undef
    if len(r["r1"])>1:
        result["criterion"]={k:{a:bool(diff[k][a][1]>0 if a in ("r1","recall")else diff[k][a][2]<0)
                                  for a in TARGETS}for k in NAMES[:2]}
        result["joint"]=all(b for sub in result["criterion"].values()for b in sub.values())
    return result


def ids(data,key,policy,lot):
    if policy=="basic":return np.arange(int(lot.max())+1)
    rows=json.loads((data/f"{key}_index.json").read_bytes())["rows"]
    assert np.array_equal(lot,[x["lot"]for x in rows])
    def group(r):
        if key=="laser":return r["group"]
        f=r["family"]
        if policy=="family"and key=="liu":return f
        return f+"-"+str(int(r["group"].rsplit("-",1)[-1])//4)
    _,compressed=np.unique([group(row)for row in rows],return_inverse=True)
    new=[]
    for j in range(lot.max()+1):
        q,=np.unique(compressed[lot==j])
        new.append(int(q))
    return np.array(new)


def panel(data,key,nboot,policy,draw_limit=None):
    nd=1 if key in HISTORICAL else 3
    if draw_limit:nd=min(nd,draw_limit)
    file=lambda d:data/("dev" if key in OLD else "data")/f"{key}{d}.npz"
    pop=[]
    setup=[]
    for d in range(nd):
        with np.load(file(d))as z:
            l=z["lot"]
            if not d:
                base=l.copy()
                group=ids(data,key,policy,base)
                lot=group[base]
            assert np.array_equal(base,l) and tuple(z["names"])==NAMES
            pop.append(lots(lot,z["posneg"]))
            setup.append(dict(checked=int(z["counts"].sum()),positive=int(z["positive"].sum()),
                              classes=z["posneg"].sum(0).tolist()))
    w,redo=resampling(key,np.column_stack(pop),nboot)
    runs=[];families={}
    for d in range(nd):
        with np.load(file(d))as z:
            h=z["hist"]
            if policy!="basic":h=lots(group,h)
            s=lots(lot,z["sizes"])
            counts=np.column_stack([pop[d],np.bincount(lot)])
            assert np.array_equal(counts[:,:2].sum(0),z["posneg"].sum(0))
            assert np.array_equal(z["sizes"][:,:,:,0,:,2:].sum((-2,-1)),z["marked"])
            setup[d]["exposure"]=z["exposure"].mean((0,1)).tolist()
            setup[d]["singleton_lots"]=int(np.sum(np.bincount(base)==1))
            values=[evaluate(s[:,i,:,0],s[:,i,:,1],h[:,i],counts,w) for i in range(3)]
            runs.append(values)
            if key=="liu" and policy=="basic":
                rows=json.loads((data/"liu_index.json").read_bytes())["rows"]
                for family in sorted({r["family"]for r in rows}):
                    ix=np.array([r["family"]==family for r in rows])
                    use=np.unique(base[ix])
                    assert np.isin(base,use).sum()==ix.sum()
                    fam=families.setdefault(family,dict(n=int(ix.sum()),lots=len(use),values=[]))
                    if not np.all(pop[d][use].sum(0)>0):continue
                    fam["values"].extend(evaluate(s[use,i,:,0],s[use,i,:,1],h[use,i],counts[use],
                                                  np.ones((1,len(use)),dtype="i8"))for i in range(3))
    group=means([means(r)for r in runs])
    paper=dict(photos=len(lot),lots=w.shape[1],redraws=redo,setup=setup,**report(group))
    paper["fits"]=[report(means([r[j]for r in runs]))for j in range(3)]
    paper["draws"]=[report(means(r))for r in runs]
    paper["by_fit_draw"]=[[{k:[float(row[m][0,a])for m in TARGETS] for a,k in enumerate(NAMES)}for row in v]for v in runs]
    for part in families.values():
        a=part.pop("values")
        if len(a)==nd*3:part.update(report(means(a)))
        else:part.update(missing_class=True)
    if families:paper["families"]=families
    print(key,len(lot),w.shape[1],*(round(paper["changes"]["decoder"][m][0],5)for m in TARGETS),flush=True)
    return paper,runs,group

def combined(panels,complete):
    q=[complete[k] for k in panels]
    group=means([x[2]for x in q])
    trials=[x[1]for x in q]
    z=report(group)
    z["photos"]=sum(x[0]["photos"]for x in q)
    z["lots"]=sum(x[0]["lots"]for x in q)
    z["fits"]=[report(means([means([d[j]for d in r])for r in trials]))for j in range(3)]
    z["draws"]=[report(means([means(r[i])for r in trials]))for i in range(min(map(len,trials)))]
    if len(q)>1:z["omit"]={k:report(means([complete[l][2]for l in panels if l!=k]))for k in panels}
    z["first"]=report(means([means(r[0])for r in trials]))
    return z


def compute(a):
    old=a.mode in ("dev","first")
    keys=OLD if old else TEST
    sets=([("historical",HISTORICAL),("previous",NEW[:3]),("previous_all",NEW)]
           if old else [("primary",TEST[:2]),("all",TEST)])
    summary={}
    for policy in (["basic"] if old else ["basic","coarse","family"]):
        all_results={}
        for k in keys:
            all_results[k]=panel(a.data,k,a.nboot,policy,1 if a.mode=="first"else None)
        out={k:v[0] for k,v in all_results.items()}
        for label,p in sets:
            z=combined(p,all_results)
            out[label]=z
            if "joint" in z:print(label,"joint",z["joint"])
            for i in ("decoder","self"):
                print(i,*[tuple(round(y,5)for y in z["changes"][i][key][:3]) for key in TARGETS])
        summary[policy]=out
        del all_results
    a.output.write_text(json.dumps(summary,indent=1,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--mode",choices=("dev","test","first"),default="test")
    parser.add_argument("--nboot",type=int,default=5000)
    compute(parser.parse_args())
