"""Controlled development engine. No evaluation dataset or target GT accepted.
Each branch gets the same seed-specific source-replay stream, initialization,
optimizer, number of scenes/updates and anchor BN running statistics. The
negative-only arm never forwards the positive or the shaded image."""
import time,math
import numpy as np
import torch
import torch.nn.functional as F
import anchors, material as m
from factorial_loss import factorial

ARMS=('replay','H','H_edge','plain_negative','st','v6_unlinked','v6','v6_no_zero','single_core',
      'four_unlinked','four','four_lift','four_inv','four_out','four_all_but_lift','four_all_but_inv','four_all_but_out')

def at_fpr_fast(gt,scores,b=.01):
    """Exact score-tie interpolation without sorting all scores. No AP here."""
    y=np.asarray(gt)
    s=np.asarray(scores)
    if s.shape!=y.shape or not np.isfinite(s).all() or not (0<=b<1) or not np.isin(y,[0,1]).all():raise ValueError('invalid ROC input')
    g=y.astype(bool,copy=False)
    p,n=int(g.sum()),int(g.size-g.sum())
    if not p or not n:raise ValueError('both classes required')
    q=s[~g]
    budget=n*b
    j=n-1-int(np.floor(budget))
    q.partition(j)
    cut=q[j]
    a=int(np.count_nonzero(q>cut)); ties=int(np.count_nonzero(q==cut))
    t=s[g]
    tp=int(np.count_nonzero(t>cut))
    alpha=(budget-a)/ties
    hit=tp+alpha*int(np.count_nonzero(t==cut))
    return dict(npos=p,nneg=n,cut=float(cut),tie_fraction=float(alpha),
                recall_at_fpr_1pct=float(hit/p),precision_at_fpr_1pct=float(hit/(hit+budget)) if hit+budget>0 else None,
                feasible_recall=tp/p,achieved_fpr=a/n)

def fused(anchor,trained,rho):
    if not 0<=rho<=1 or anchor.keys()!=trained.keys():raise ValueError('state dict or coefficient')
    if rho==0:return anchor
    return {k:(v*(1-rho)+trained[k]*rho if v.is_floating_point() else v.clone()) for k,v in anchor.items()}

def epochs(n,take,seed):
    if n<1:raise ValueError('empty pool')
    gen=np.random.default_rng(seed)
    return np.concatenate([gen.permutation(n) for i in range(math.ceil(take/n))])[:take]

def collate(items,device):
    # Keep image bytes uint8 until the current batch; sequential (B,4,H,W,C).
    xx=torch.as_tensor(np.stack([i['images'] for i in items]),device=device)
    masks={k:torch.as_tensor(np.stack([r[k] for r in items]),device=device)[:,None]
           for k in ('placement','core','support','edge','nuisance','teacher')}
    return xx,masks

def special(net,im,roi,arm):
    v,c,a,h,j,t=[roi[k] for k in ('placement','core','support','edge','nuisance','teacher')]
    if arm.startswith('four'):
        x=im.transpose(0,1).reshape(-1,*im.shape[2:]).permute(0,3,1,2).contiguous().float()/255.
        logits=net(x).chunk(4)
        weights={'w_lift':.1,'w_inv':.1,'w_out':.05}
        for k in ['lift','inv','out']:
            if arm=='four_all_but_'+k:weights['w_'+k]=0
            if arm in ['four_lift','four_inv','four_out'] and arm!='four_'+k:weights['w_'+k]=0
        term,log=factorial(logits,c,a,j,v,linked=arm!='four_unlinked',**weights)
        return term
    def view(i):return im[:,i].permute(0,3,1,2).contiguous().float()/255.
    if arm=='single_core':
        return .20*(F.softplus(-net(view(1)))*c).flatten(1).sum(1).div(c.flatten(1).sum(1)).mean()
    z=net(view(0))
    if arm=='st':
        # A named confidence-gated pseudo-label reference, not an external implementation.
        confident=(t<=.05)|(t>=.95)
        return .20*anchors.seg(z,(t>=.95).float(),confident)
    if arm=='plain_negative':v=torch.ones_like(v)
    w=v.float()*(1.+(0. if arm in ('H','plain_negative') else 1.)*h.float())
    zero=.08*(F.softplus(z)*w).sum()/w.sum().clamp_min(1)
    if arm in ('H','H_edge','plain_negative'):return zero
    zp=net(view(1))
    pos=.20*anchors.seg(zp,c.float(),v|c)
    base=pos+(zero if arm!='v6_no_zero' else 0)
    if arm=='v6_unlinked':return base
    q,p=z.sigmoid(),zp.sigmoid()
    outside=v&~a
    keep=(torch.abs(q-p)*outside).sum()/(outside.sum()+1e-6)
    delta=(F.relu(.2-p+q)*c).sum()/(c.sum()+1e-6)
    return base+.03*(keep+delta)

def adapt(state,source,bank,seed,arm,device='cuda',*,updates=100,batch=8,lr=.00005,progress=None):
    if arm not in ARMS:raise ValueError('arm '+arm)
    anchors.setup(seed)
    net=m.model()
    net.load_state_dict(state,strict=True)
    net.to(device).train()
    for layer in net.modules():
        if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm):layer.eval()
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01)
    X,Y=anchors.data_tensors(*source,device)
    sx=epochs(len(X),batch*updates,50007+seed).reshape(updates,batch)
    want=arm!='replay'
    if want:
        tx=epochs(len(bank),batch*updates,70211+seed).reshape(updates,batch)
        XX,MM=collate(bank,device)
    history=[]
    if device=='cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    for step,ii in enumerate(sx):
        ix=torch.as_tensor(ii,device=device)
        opt.zero_grad(set_to_none=True)
        loss=anchors.seg(net(X.index_select(0,ix)),Y.index_select(0,ix))
        if want:
            jj=torch.as_tensor(tx[step],device=device)
            im=XX.index_select(0,jj)
            roi={k:r.index_select(0,jj) for k,r in MM.items()}
            loss=loss+special(net,im,roi,arm)
        loss.backward()
        opt.step()
        history.append(loss.detach())
        if progress is not None:progress.update(arm=arm,cap=len(bank),seed=seed,step=step+1)
    mean=float(torch.stack(history).mean())
    elapsed=time.monotonic()-start
    if not np.isfinite(mean):raise FloatingPointError('invalid training loss')
    ret=anchors.cp(net)
    bn=[k for k in ret if k.endswith(('running_mean','running_var','num_batches_tracked'))]
    assert bn and all(torch.equal(ret[k],state[k]) for k in bn)
    return ret,dict(seed=seed,arm=arm,cap=len(bank),updates=updates,lr=lr,batch=batch,
                    seconds=elapsed,loss=mean,bn_buffers=len(bn),sha256=anchors.state_hash(ret),
                    peak_gib=torch.cuda.max_memory_allocated()/2**30 if device=='cuda' else None)
