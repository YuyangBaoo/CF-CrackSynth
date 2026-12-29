"""Proposed 2 x 2 treatment loss. Reference implementation only. PyTorch >= 2.
Nothing in this file is a trained model. Use with the same source replay, optimizer,
frozen BN buffers and input views for the link-free control. No target GT input.
Order of logits is always 00,10,01,11 (first bit = injection).
"""
import torch
import torch.nn.functional as F

def _mean(v, m):
    # Average within each active scene first. Images with an empty region do
    # not contribute to a masked loss. If all are empty return connected zero.
    den = m.flatten(1).sum(1)
    per = (v * m).flatten(1).sum(1) / den.clamp_min(1)
    return per.sum() / (den > 0).sum().clamp_min(1)

def factorial(logits, core, support, nuisance, placement, *,
              margin=.2, w_core=.2, w_lift=.1, w_inv=.1, w_out=.05, linked=True):
    """All tensors [B,1,H,W], logits unrestricted and masks binary.
    M must contain all changed crack pixels *after* resampling and augmentation.
    J contains changed nuisance pixels. V is a placement constraint only.
    Returned loss is ADDED to the independently computed source replay loss.
    linked=False gives positive BCE on identical views with no inter-view terms.
    All defaults are proposed constants, not validation-selected results.
    """
    if len(logits)!=4 or logits[0].ndim!=4 or logits[0].shape[1]!=1:
        raise ValueError('expected 4 [B,1,H,W] tensors')
    masks=(core,support,nuisance,placement)
    if any(x.shape != logits[0].shape or x.device!=logits[0].device for x in (*logits,*masks)):
        raise ValueError('align all shapes and devices')
    if any(not torch.all((m==1)|(m==0)) for m in masks):
        raise ValueError('masks must be binary')
    if not 0<margin<=1 or any(w<0 for w in (w_core,w_lift,w_inv,w_out)):
        raise ValueError('invalid constants')
    c,m,j,v = [x.bool() for x in masks]
    if (c & ~m).any() or (m & ~v).any() or not c.flatten(1).any(1).all():
        raise ValueError('require nonempty core per scene and C subset M subset V')
    z = [u.float() for u in logits]
    p00,p10,p01,p11=[u.sigmoid() for u in z]
    plus = .5*(_mean(F.softplus(-z[1]),c) + _mean(F.softplus(-z[3]),c))
    def lift(after,before):
        t=before.detach()
        return _mean(F.relu(t+margin*(1-t)-after),c)
    increase=.5*(lift(p10,p00)+lift(p11,p01))
    inv=.5*(_mean((p01-p00.detach()).abs(),j)+_mean((p11-p10.detach()).abs(),j))
    outside=.5*(_mean((p10-p00.detach()).abs(),~m)+_mean((p11-p01.detach()).abs(),~m))
    loss=w_core*plus
    if linked:
        loss=loss+w_lift*increase+w_inv*inv+w_out*outside
    with torch.no_grad():
        change0,change1=p10-p00,p11-p01
        log=dict(core=plus.detach(),lift=increase.detach(),inv=inv.detach(),out=outside.detach(),
                 response0=_mean(change0,c),response1=_mean(change1,c),
                 abs_interaction=_mean((change1-change0).abs(),c),
                 nuisance_delta=_mean((p01-p00).abs(),j),n_j=int(j.flatten(1).any(1).sum()))
    return loss, log
