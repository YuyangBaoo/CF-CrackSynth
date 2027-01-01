import sys, time
from pathlib import Path as P
import numpy as np
from point_checks import checks,inventory
from point_checks.files import seq, Maps,read
from coherent import pair,load
D=P('../data')
def take(path, rgb, pri, sites, values, models, test=False):
    out=[]
    for q in seq(len(rgb),4):
        t=pair(models,np.array(rgb[q]),np.array(pri[q]),sites[q],values[q])
        if test and q.start==0:
            z=pair(models,np.array(rgb[q]),np.array(pri[q]),sites[q],values[q],exhaustive=True)
            who=np.concatenate(values[q]).astype(bool)
            for s in models[1]:
                trial=z['withdraw'+str(s)][who].astype('i4')
                calc=t['withdraw'+str(s)].astype('i4')
                error=abs(trial-calc)
                print('all versus sparse',s,len(who),len(calc),error.max(initial=0),np.sum(error!=0),np.sum((trial<0)!=(calc<0)))
                assert error.max(initial=0)<=1 and not ((trial<0)!=(calc<0)).any()
        out.append(t)
    r={k:np.concatenate([v[k] for v in out]) for k in out[0]}
    np.savez_compressed(path,**r)
    return r
def main():
    panels, fits, limit, shard, shards, test, dest=sys.argv[1:]
    seeds=list(map(int,fits))
    models=load(D,seeds)
    start=time.monotonic();done=0;npos=0
    for k in panels.split(','):
        root=D/'surveys'/k
        rows,x=inventory.load(root)
        pri=np.load(root/'prior.npy',mmap_mode='r')
        loc,t=checks.get(root,'both-128-0',rows)
        for q in seq(min(len(rows),int(limit)),32):
            if q.start//32%int(shards)!=int(shard):continue
            key=k+'/b%04d'%q.start
            path=P(dest)/(key+'.npz')
            if path.exists():continue
            path.parent.mkdir(exist_ok=True,parents=True)
            temp=path.with_suffix('.part.npz')
            r=take(temp,x[q],pri[q],loc[q],t[q],models,test=='1')
            d=Maps(P('../scratch/independent')/key)
            d.seals=read(P('../out/independent')/(key+'.json'))['seals']
            for s in seeds:
                np.testing.assert_array_equal(r['base'+str(s)],d.fetch('all_'+str(s))[:len(t[q])])
            temp.replace(path)
            done+=len(t[q]);npos+=len(r['withdraw'+str(seeds[0])])
            print(key,done,npos,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':main()
