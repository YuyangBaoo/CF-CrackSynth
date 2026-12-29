"""Simple inspection budget. The sorting function has no reference input.
Card indices follow the prescribed parent order, then increasing row and column.
Scores are means, not calibrated probabilities. Workload is card count only.
"""
import numpy as np,hashlib
def bins(a):
    if a.ndim!=2 or min(a.shape)<16:raise ValueError('need 16 rows and columns')
    h,w=a.shape
    y=np.arange(17)*h//16;x=np.arange(17)*w//16
    typ=np.float64 if a.dtype.kind=='f' else np.int64
    sums=np.add.reduceat(np.add.reduceat(a,y[:-1],axis=0,dtype=typ),x[:-1],axis=1)
    return sums,(np.diff(y)[:,None]*np.diff(x))
def cell_scores(a):
    sums,area=bins(a)
    return sums/area
def scores_batch(p):
    if p.shape[1:]!=(256,256):return np.stack([cell_scores(r) for r in p])
    return p.reshape(len(p),16,16,16,16).mean((2,4),dtype=np.float64)
def allocate(scores,budget):
    assert scores.ndim==3 and scores.shape[1:]==(16,16) and np.isfinite(scores).all()
    n=len(scores)
    if not 0<budget<=256:raise ValueError('cards')
    return np.argsort(-scores.ravel(),kind='stable')[:budget*n]
def assess(scores,counts,valid=None):
    scores=np.asarray(scores);counts=np.asarray(counts)
    if scores.shape!=counts.shape or counts.sum()==0:raise ValueError('reference')
    n=len(scores)
    pos=(counts.sum((1,2))>0)
    out={}
    for b in (5,6):
        idx=allocate(scores,b)
        y=counts.ravel()[idx]
        one=np.bincount(idx[y>0]//256,minlength=n)>0
        n0=int((~pos[idx//256]).sum())
        out[str(b)]=dict(cards=len(idx),n_parents=n,positive_cards=int((y>0).sum()),
            positive_parents=int(pos.sum()),reached_parents=int(one.sum()),
            reach=float(one.sum()/pos.sum()),reference_capture=float(y.sum()/counts.sum()),
            captured_pixels=int(y.sum()),reference_pixels=int(counts.sum()),
            cards_without_reference=int((y==0).sum()),cards_on_empty_parents=n0,
            selected_hash=hashlib.sha256(idx.astype('<i8').tobytes()).hexdigest(),
            fully_void=int((np.asarray(valid).ravel()[idx]==0).sum()) if valid is not None else 0)
    return out
