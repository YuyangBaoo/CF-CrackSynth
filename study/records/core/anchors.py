"""Real-source-only development anchors. No target data or held-out metrics."""
import random,time,hashlib,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import material as m

def setup(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=False

def state_hash(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):
        h.update(k.encode()+b'\0'+str(v.dtype).encode()+b'\0'+str(tuple(v.shape)).encode()+b'\0')
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def cp(net):return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}

def seg(logit,y,mask=None):
    y=y.float()
    b=F.binary_cross_entropy_with_logits(logit,y,pos_weight=y.new_tensor([1.15]),reduction='none')
    p=logit.sigmoid()
    if mask is None:
        b=b.mean()
    else:
        b=(b*mask).sum()/mask.sum().clamp_min(1)
        p=p*mask
        y=y*mask
    axes=(1,2,3)
    tp=(p*y).sum(axes)
    fp=(p*(1.-y)).sum(axes)
    fn=((1.-p)*y).sum(axes)
    return b+(1.-(tp+1e-6)/(tp+.27*fp+.73*fn+1e-6)).mean()

def data_tensors(x,y,device):
    return m.image_tensor(x,device),torch.as_tensor(y[:,None],device=device,dtype=torch.float32)

def train(x,y,seed,epochs=120,batch=16,lr=.001,device='cuda',progress=None):
    setup(seed)
    net=m.model().to(device).train()
    X,Y=data_tensors(x,y,device)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01)
    rg=np.random.default_rng(41713+seed)
    hist=[]
    t=time.monotonic()
    steps=0
    for ep in range(1,epochs+1):
        ix=rg.permutation(len(x))
        ls=[]
        for j in range(0,len(x),batch):
            take=torch.as_tensor(ix[j:j+batch],device=device)
            opt.zero_grad(set_to_none=True)
            loss=seg(net(X.index_select(0,take)),Y.index_select(0,take))
            loss.backward()
            opt.step()
            ls.append(loss.detach())
            steps+=1
        avg=float(torch.stack(ls).mean())
        if not np.isfinite(avg):raise FloatingPointError('nonfinite training loss')
        hist.append(avg)
        elapsed=round(time.monotonic()-t,3)
        if progress is not None:progress.update(seed=seed,epoch=ep,seconds=elapsed,steps=steps,avg=avg)
    ck=cp(net)
    return ck,dict(seed=seed,N=len(x),epochs=epochs,batch=batch,steps=steps,lr=lr,seconds=elapsed,loss=hist,
                   sha256=state_hash(ck),peak_gib=torch.cuda.max_memory_allocated()/2**30 if device=='cuda' else None)

def develop(z,seeds=(0,1,2),progress=None,device='cuda',out=None):
    fit,proxy,val=m.dev_split(z)
    assert [len(a) for a in [fit,proxy,val]]==[783,196,139]
    x,y=m.arr(z,fit,need_mask=True)
    logs=[]
    models={}
    for seed in seeds:
        ck,log=train(x,y,seed,device=device,progress=progress)
        models[seed]=ck
        logs.append(log)
        if out is not None:
            out=Path(out)
            with (out/f'tut{seed}.pt').open('xb') as f:torch.save(ck,f)
            with (out/f'tut{seed}.json').open('x') as f:json.dump(log,f)
    return models,logs
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('archive')
    p.add_argument('out',type=Path)
    p.add_argument('--reproduce-selection',action='store_true')
    args=p.parse_args()
    if not args.reproduce_selection:p.error('The original selection is supplied. Use bridge.py for the one-seed pilot.')
    args.out.mkdir(parents=True,exist_ok=False)
    f,z=m.open_archive(args.archive)
    with f,z:develop(z,out=args.out)
