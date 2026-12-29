"""Diagnostic comparisons with coverage-first choices on the very same top-k
union. Added after the initial review results in the historical study. No fitting.
Keep the historical and later replication tables apart. This supplement is
descriptive and does not replace the registered list of primary comparisons."""
import sys,heapq,collections,itertools,json
from pathlib import Path
import numpy as np
import review_choice as rc
import aggregate as ag
def allocate(q,base,k):
    """In rounds, prefer images with fewer places already allocated. Break ties
    by the next candidate's rank and then the lower image ID. Counts include base."""
    seen=collections.Counter(int(x)//256 for x in base);bins=collections.defaultdict(list)
    for j,x in enumerate(q):bins[int(x)//256].append((j,int(x)))
    pool=[(seen[g],items[0][0],g,0) for g,items in bins.items()]
    heapq.heapify(pool);chosen=[]
    for _ in range(k):
        n,idx,g,i=heapq.heappop(pool)
        chosen.append(bins[g][i][1])
        if i+1<len(bins[g]):heapq.heappush(pool,(n+1,bins[g][i+1][0],g,i+1))
    return chosen
def coverage(a,b):
    left=set(a);right=set(b);both=left&right
    d=len(a)-len(both)
    l=[i for i in a if i not in right];r=[i for i in b if i not in left]
    # Each side independently spreads its quota, including the same common cells.
    q=sorted(both)+allocate(l,both,(d+1)//2)+allocate(r,both,d//2)
    # Spread as much as possible over the whole union, even at the cost of
    # dropping common cells. Use the minimum rank, second rank, then cell ID.
    ra={int(x):i for i,x in enumerate(a)};rb={int(x):i for i,x in enumerate(b)};k=len(a)
    v=sorted(left|right,key=lambda x:(min(ra.get(x,k),rb.get(x,k)),max(ra.get(x,k),rb.get(x,k)),x))
    u=allocate(v,[],k)
    assert len(set(u))==len(set(q))==k and both<=set(q)
    assert len({i//256 for i in u})==min(k,len({i//256 for i in v}))
    return np.array(q),np.array(u)
def analyze(path,q):
    with np.load(path,allow_pickle=False) as ar:
        tot=ar['total_image'];n=len(tot);k=n*q;group=np.arange(n*256)//256
        a,b=ar['anchor'][:k],ar['probe'][:k]
        v=np.full(n*256,-1,int);v[ar['indices']]=ar['positive']
    p,cert=rc.choose(a,b,group);y,z=coverage(a,b)
    for name,ids in [('protected',p),('spread_split',y),('spread_union',z),('merge',rc.interleave(a,b)),('split',rc.even_split(a,b))]:
        assert v[ids].min()>=0
        pos=ids[v[ids]>0];wc,wi=rc.risk(a,b,ids,group)
        if name in ('split','protected','spread_split'):
            assert wc==cert['worst_cards'] and wi>=cert['worst_images']
        yield dict(method=name,hit=len(pos)/k,reach=len(set(group[pos]))/(tot>0).sum(),capture=v[ids].sum()/tot.sum(),
                exposed_cards=wc/k,exposed_images=wi/n,represented=len(set(group[ids]))/n,
                on_blank=(tot[group[ids]]==0).mean(),all_shared=int((set(a)&set(b))<=set(ids)))
def run(root,out,rep=True):
    rows=[]
    sources=[('historical',root/'reviews',ag.read(root/'reviews/complete.json')['files'])]
    if rep:sources.append(('replication',root/'deep/reviews',ag.read(root/'deep/results/complete.json')['ledgers']))
    for stage,folder,files in sources:
        for rel,h in sorted(files.items()):
            p=folder/rel;assert ag.sha(p)==h
            b,st,f=rel.split('/');s,t=st.split('_to_')
            for q in (5,6):
                for r in analyze(p,q):rows.append(dict(stage=stage,branch=b,source=s,target=t,seed=int(Path(f).stem),q=q,**r))
    ag.write(out/'cover_runs.csv',rows)
    for name,extra in [('cover',[]),('cover_target',['target'])]:
        axes=['stage','branch','q','method']+extra
        result=[]
        for key,block in sorted(ag.grouping(rows,axes).items()):
            v=dict(zip(axes,key));v['n']=len(block)
            for field in ('hit','reach','capture','exposed_cards','exposed_images','represented','on_blank','all_shared'):
                v[field]=ag.ave(a[field] for a in block)
            result.append(v)
        ag.write(out/(name+'.csv'),result)
    print(len(rows),'comparators checked')
if __name__=='__main__':run(*map(Path,sys.argv[1:3]),rep='--past-only' not in sys.argv)
