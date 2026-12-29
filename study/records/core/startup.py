"""Source only. Fixed epoch real-data anchors trained from scratch on grouped roles.
Models are immutable. Validation is never used here. Use one seed at a time."""
import torch,json,time,os
from pathlib import Path
import matrix,anchors,scenes,material as m
def load(path):
    path=Path(path)
    md=json.loads((path/'anchor.json').read_text())
    ck=torch.load(path/'anchor.pt',map_location='cpu',weights_only=True)
    assert md['sha256']==anchors.state_hash(ck) and md['epochs']==120
    return ck,md
def fit(z,ids,folder,seed=0,progress=None):
    for a in ids:
        d=m.D[a]
        dest=Path(folder)/d/str(seed)
        names,xy=matrix.samples(z,d,labeled=True)
        if (dest/'anchor.json').exists():
            _,md=load(dest)
            assert md['fit_digest']==scenes.ids_digest(names) and md['seed']==seed and md['source']==d
            continue
        if progress is not None:progress.update(source=d,seed=seed)
        dest.mkdir(exist_ok=False,parents=True)
        state,meta=anchors.train(*xy,seed,progress=progress)
        meta.update(source=d,fit_digest=scenes.ids_digest(names))
        torch.save(state,dest/'anchor.pt')
        (dest/'anchor.json').write_text(json.dumps(meta,indent=2))
        checked,info=load(dest)
        del checked,state,xy
        torch.cuda.empty_cache()
    return True
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('parts')
    p.add_argument('out')
    p.add_argument('--source-indices',type=int,nargs='+',default=[0,3])
    p.add_argument('--seed',type=int,choices=(0,1,2),default=0)
    args=p.parse_args()
    f,z=m.open_archive(args.parts)
    with f,z:fit(z,args.source_indices,args.out,args.seed)
