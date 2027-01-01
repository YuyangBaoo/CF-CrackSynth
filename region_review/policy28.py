"""Create peer cutoffs without dense scoring, then reconstruct the frozen score fields."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse,os,json,time,hashlib
from types import SimpleNamespace
import numpy as np
from point_checks import scores,checks
from point_checks.files import read,verify,seq,file_sha,save
from paired_rule import RAW,levels,at_level
from paired_audit import hist,area,nearest
from reference_scores import regions
from estimates import OLD,lot_index

HERE=Path(__file__).resolve().parent
EARLIER=("airport","a12","xu","brazil")
HIST=OLD+EARLIER
ARMS=len(RAW)


def home(k):
    if k in OLD:return Path("common_mask/../data/surveys")/k
    if k in EARLIER:return Path("common_mask/surveys")/k
    return Path("surveys")/k


def file_path(k,d,i):
    if k in OLD:
        assert d==0
        return Path(f"common_mask/paired/{k}/b{i:04d}.npz")
    folder=Path("common_mask") if k in EARLIER else Path(".")
    return folder/f"predictions/{k}/draw{d}/b{i:04d}.npz"


def load(k,d):
    root=home(k)
    verify(root/"index.json", read(root.parent/"photo_seal.json")[k])
    rows=read(root/"index.json")["rows"]
    q,t=checks.get(root,f"both-128-{d}",rows)
    mass=np.stack([area(z) for z in q]).astype("i4")
    codes=np.empty((len(rows),3,2,256,256),dtype="i2")
    if k not in OLD:
        ref=file_path(k,d,0).parents[2]/"seal.json"
        loc=read(ref)["maps"]
    for ix in seq(len(rows),32):
        path=file_path(k,d,ix.start)
        if k not in OLD:
            verify(path,loc[f"{k}/draw{d}/b{ix.start:04d}"])
        with np.load(path) as f:
            for s in range(3):
                for j,key in enumerate(("base","map")):
                    codes[ix,s,j]=f[key+str(s)]
    return SimpleNamespace(panel=k,d=d,rows=rows,loc=q,ans=t,weight=mass,code=codes,lot=lot_index(rows))


def references(inp):
    if inp.panel in OLD:
        from point_checks.panels import Archive
        arc=Archive(Path("common_mask/../data/datasets"),inp.panel,verify=True)
    elif inp.panel in EARLIER:
        from collections_data import Source
        arc=Source(Path("common_mask/sources"),inp.panel)
    else:
        from final_sources import Source
        arc=Source(Path("sources"),inp.panel)
    truth=np.empty_like(inp.weight)
    with arc:
        for i,row in enumerate(inp.rows):
            y=arc.reference(row)
            np.testing.assert_array_equal(y.ravel()[inp.loc[i].pixel],inp.ans[i])
            t=scores.counts(y,inp.loc[i])
            assert np.array_equal(inp.weight[i],t.sum(0))
            truth[i]=t[0]
    return truth


def process(inp,mode,threads,limit=0):
    k,d=inp.panel,inp.d
    rated=mode in ("score","development")
    prefile=Path("thresholds")/k/f"d{d}.npz"
    if mode=="score":
        assert k not in HIST
        verify(prefile,read("thresholds/seal.json")["outputs"][k+f"/d{d}.npz"])
    if mode=="development":assert k in HIST
    truth=references(inp) if rated else None
    tick=time.monotonic()
    lot=inp.lot
    n,L=len(lot),int(lot.max()+1)
    cut=np.zeros((n,3,ARMS),dtype='i4')
    bracket=np.zeros((n,3,ARMS,4),dtype='i8')
    volume=np.zeros((n,3,ARMS),dtype='i8')
    digest=np.zeros((n,3,32),dtype='u1')
    total=np.zeros((n,3,4),dtype='i4')
    if rated:
        stat=np.zeros((n,3,ARMS,2,6,4),dtype='i8')
        rates=np.zeros((L,3,ARMS,2,65536),dtype="u4")
        marked_true=np.zeros((n,3,3),dtype='i8')
    def one(task):
        l,s=task
        ix=np.flatnonzero(lot==l)
        stack=np.empty((len(ix),ARMS,256,256),dtype='i2')
        for u,i in enumerate(ix):
            stack[u]=levels(*inp.code[i,s],inp.weight[i]>0)
            digest[i,s]=np.frombuffer(hashlib.sha256(stack[u].tobytes()).digest(),dtype='u1')
        budget=((stack[:,0]>=0)*inp.weight[ix]).sum((1,2))
        for j in range(1,ARMS):
            if len(ix)<2:continue
            bins=np.stack([hist(stack[u,j],inp.weight[i]) for u,i in enumerate(ix)])
            overall=bins.sum(0)
            for i,z,ar in zip(ix,budget.sum()-budget,bins):
                if not z:
                    cut[i,s,j]=32768
                    bracket[i,s,j]=0,0,0,32768
                    continue
                f=(overall-ar).cumsum()
                idx=int(np.searchsorted(f,z,side="left"))
                a=0 if idx==0 else f[idx-1]
                b=f[idx]
                val=32767-idx
                bracket[i,s,j]=z,a,b,val
                cut[i,s,j]=val+int(z-a<=b-z)
        if rated:
            coll=np.zeros((ARMS,2,65536),dtype='i8')
        for u,i in enumerate(ix):
            w=inp.weight[i]
            valid=w>0
            codes=stack[u]
            decisions=(codes>=cut[i,s,:,None,None])&valid
            volume[i,s]=(w*decisions).sum((1,2))
            anchor=codes[0]>=0
            for col,(j,x) in enumerate(((1,0),(7,4))):
                mark,obj,ok=at_level(anchor,codes[x],valid,cut[i,s,j])
                assert np.array_equal(mark,decisions[j])
                total[i,s,2*col:2*col+2]=ok.sum(),(ok&obj["risk"]).sum()
            if rated:
                a=truth[i];b=w-a
                labels=np.stack((a,b))
                for j in range(ARMS):
                    coll[j]+=scores.histogram(labels,codes[j])
                    stat[i,s,j,0]=regions(decisions[j],a,b)
                    if cut[i,s,j]==0:stat[i,s,j,1]=stat[i,s,j,0]
                    else:stat[i,s,j,1]=regions(valid&(codes[j]>=0),a,b)
                # Area and number at different stages are independent checks on the aggregation.
                observed=stat[i,s,:,0].sum(1)
                assert np.array_equal(volume[i,s],observed[:,2:].sum(1))
                for jj,j in enumerate([1,7]):
                    assert total[i,s,2*jj]==observed[j,0]
                    assert observed[j,1]-observed[0,1]<=total[i,s,2*jj+1]
                for z,j in enumerate((0,1,7)):
                    marked_true[i,s,z]=np.count_nonzero(decisions[j]&(a>0))
        if rated:
            assert coll.max()<2**32
            rates[l,s]=coll
        return l,s
    tasks=[(l,s)for l in range(L) for s in range(3)]
    with ThreadPoolExecutor(threads)as pool:
        for ix,z in enumerate(pool.map(one,tasks[:limit or None])):
            if ix%16==0:print(k,d,z,ix+1,len(tasks),round(time.monotonic()-tick,1),flush=True)
    if limit:return
    vals=dict(lot=lot,names=np.array(RAW),cut=cut,bracket=bracket,exposure=total,
              marked=volume,field_sha=digest,counts=np.array([len(a)for a in inp.ans]),
              positive=np.array([a.sum()for a in inp.ans],dtype="i8"))
    prefile.parent.mkdir(exist_ok=True,parents=True)
    if mode=="score":
        with np.load(prefile) as f:
            for key in vals:np.testing.assert_array_equal(vals[key],f[key])
    else:
        np.savez_compressed(prefile,**vals)
    if rated:
        pn=np.column_stack([truth.sum((1,2)),inp.weight.sum((1,2))-truth.sum((1,2))])
        if mode=="development":
            with np.load(Path("common_mask/statistics")/k/f"d{d}.npz") as original:
                assert np.array_equal(pn,original["posneg"])
                assert np.array_equal(cut[:,:,4],original["cut"])
                assert np.array_equal(rates[:,:,[0,4]],original["hist"])
                assert np.array_equal(stat[:,:,[0,4],0],original["sizes"][:,:,[0,2]])
        out=Path("outcomes")/k/f"d{d}.npz"
        out.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(out,**vals,sizes=stat,hist=rates,posneg=pn,marked_true=marked_true)
        print(k,d,file_sha(out),flush=True)
    print("operating",k,d,file_sha(prefile),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["development","pre","score"])
    parser.add_argument("datasets",nargs="+")
    parser.add_argument("--threads",type=int,default=5)
    parser.add_argument("--draws",type=int,nargs="+",default=[0])
    parser.add_argument("--limit",type=int,default=0)
    args=parser.parse_args()
    for key in args.datasets:
        for d in args.draws:
            process(load(key,d),args.mode,args.threads,args.limit)
