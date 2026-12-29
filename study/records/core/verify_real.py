"""Independent direct calculation on 87 retained validation images.
Compares the optimized path with the original CPU routines, including ties.
"""
import sys,json,torch,numpy as np
from pathlib import Path
import anchors,scorelab as sl,material as m,metrics_ref,evaluate,observer,trainlab as tl
def run(z,fit,results):
    anchors.setup(0);torch.set_num_threads(1)
    target=m.D[4];source=m.D[3]
    data=sl.items(z,target,'val')
    at=tl.route(fit,'A',source,target)
    report=tl.route(results,'A',source,target)
    out={}
    for name in ['H','v6','v6_unlinked','probe']:
        net,md=sl.get_net(fit,at,tl.read(at/'complete.json'),name,0)
        x=data['rgb'];y=data['y']
        if name=='probe':
            p=observer.apply(net,x,md['estimate'],list(observer.CONTROLS))[name]
        else:p=m.predict(net,x,batch=8)
        legacy=evaluate.regions(data['ref'],p)
        gold=tl.read(report/(name+'_0.json'))
        opt=gold['structure']['regions']
        assert all(legacy[k]==opt[k] for k in legacy)
        r=metrics_ref.at_fpr(y,p,.01)
        q=gold['score']
        err=[abs(r['ap']-q['ap'])]+[abs(r[k]-q['budgets']['0.01'][k]) for k in ('recall','precision','achieved_fpr','tie_fraction')]
        assert max(err)<1.e-10
        hist=[evaluate.structure(a>=gold['cal']['threshold'],b) for a,b in zip(p,y)]
        for j,k in enumerate(['n_pred','n_gt','tp','dice','cldice','bf1']):
            np.testing.assert_allclose([h[k] for h in hist],[v[j] if v[j] is not None else np.nan for v in gold['images']],rtol=0,atol=1e-10,equal_nan=True)
        out[name]=dict(error=max(err),images=len(y),legacy_and_queue=True,structure=True)
        print(name,'ok',flush=True)
    return out
if __name__=='__main__':
    parts,fit,results,out=map(Path,sys.argv[1:])
    f,z=m.open_archive(parts)
    with f,z:tl.dump(out,run(z,fit,results))
