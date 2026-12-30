"""Illustrative, post hoc strata. No estimates depend on this rule or any displayed crop."""
import numpy as np,json,sys
from pathlib import Path
METHODS=['H','v6_unlinked','v6']
def read(p):return json.loads(p.read_text(encoding='utf8'))
def choose(root):
    root=Path(root)
    names=[root/'panelresults'/('cracktree260_0_'+a)for a in METHODS]
    assert all(read(p.with_suffix('.json'))['threshold']==0.1 for p in names)
    mats=[]
    for p in names:
        with np.load(p.with_suffix('.stats.npz'))as q:mats.append(q['operating'])
    meta=read(root/'panelcache/ready.json')['items']
    T,F,P,N=np.stack(mats).transpose(2,0,1)
    assert np.all(P==P[:1])and np.all(N==N[:1])
    dice=2*T/(P+T+F)
    # Class 2 only means only class 2 among scored reference crack classes.
    only2=np.array([sum(v['mask_mass'][2:8])==0 and v['mask_mass'][1]>0 for v in meta])
    pos=P[0]>0
    d=dice[2]-dice[0]
    out=[]
    for description,ids,criterion in [('Gain',only2 & (d>0),d),('Loss',only2 & (d<0),d),
                                       ('Other crack labels',pos&~only2,P[0]),('No crack label',~pos,F[2])]:
        seq=sorted(np.flatnonzero(ids),key=lambda j:(criterion[j],meta[j]['meta']['uid']))
        k=(len(seq)-1)//2
        j=seq[k]
        out.append(dict(name=description,n=len(seq),position=k+1,zero_index=int(j),uid=meta[j]['meta']['uid'],
                        tp=T[:,j].tolist(),fp=F[:,j].tolist(),pos=int(P[0,j]),neg=int(N[0,j]),diff=float(d[j]),
                        dice=dice[:,j].tolist(),classes=meta[j]['tags'],source='cracktree260',seed=0,t=0.1))
    print('omitted tied class 2 positives',int((only2&(d==0)).sum()))
    return out
if __name__=='__main__':
    data=choose(sys.argv[1])
    print([(k['name'],k['zero_index'],k['uid'],k['n'],k['tp'],k['fp'],k['pos'],k['classes'])for k in data])
    (Path(__file__).parent/'data/cases.json').write_text(json.dumps(data,indent=1),encoding='utf8')
