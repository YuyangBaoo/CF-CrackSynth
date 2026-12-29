"""Whitened directional response controls on the two development routes only."""
import numpy as np,torch,json
from pathlib import Path
from scipy.optimize import nnls
import ruler as ru, spectral as sp, anchors
def direction(p,n,u,arm,idx=None):
    K=p.shape[1]
    if idx is None:idx=list(range(K))
    p,n,u=[x[:,idx] for x in (p,n,u)]
    if 'shift' in arm:n=np.roll(n,len(n)//2,axis=0)
    if 'native' in arm:n=np.broadcast_to(u.mean(0),n.shape)
    scale=u.std(0).clip(1e-5)
    D=(p-n)/scale
    Q=np.cov((u/scale).T)+.1*np.eye(len(idx))
    root=np.linalg.cholesky(Q)
    if 'scene' in arm:D=D.reshape(64,-1,len(idx)).mean(1)
    T=np.linalg.solve(root,D.T).T
    if 'unit' in arm:T=T/np.linalg.norm(T,axis=1,keepdims=True).clip(1e-8)
    v=T.mean(0)
    w,err=nnls(root.T,v)
    norm=np.linalg.norm(root.T@w)
    out=np.zeros(K)
    out[idx]=w/scale/max(norm,1.e-12)
    return out
def run(C,out,progress):
    res={}
    for r,d in C.items():
        anchors.setup(0)
        progress.update(route=r,stage='fit')
        items,t,cal=sp.bank(d['tx'],d['tid'],d['xy'][1],d['ids'])
        net=ru.prepnet(d['state'])
        P=sp.inputs(net,items,t)
        W={}
        for arm in ['moment','moment_shift','moment_native','unit','unit_shift','unit_native','unit_scene','unit_scene_shift','unit_scene_native']:
            W[arm]=direction(*P,arm)
            if arm in ('moment','unit','unit_scene'):W[arm+'_photo']=direction(*P,arm,idx=range(9))
        progress.update(stage='verify')
        res[str(r)]=dict(cal=cal,weights={k:w.tolist() for k,w in W.items()},tv=sp.evals(net,d['tv'],t,W))
        Path(out).write_text(json.dumps(res,indent=2))
    return res
