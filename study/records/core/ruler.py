"""Development probe of frozen scale responses.
Only RGB, source masks and weights are passed to the intervention constructors.
All random draws depend on stable strings or a fixed integer seed."""
import numpy as np,torch,time,hashlib,json
from torch.nn import functional as F
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from PIL import Image
import material as m, anchors, intervention as it,scalecheck as sc
from pathlib import Path
from functools import partial
R=(.62,1.25,2.5,5.)
ALPHA=(.14,.24,.36,.52)
def perm(ids,lab):
    return sorted(range(len(ids)),key=lambda i:m.sid('cpeng.ruler.1|'+lab+'|'+ids[i]))
def draw(mask,rng):
    a=np.asarray(mask,dtype=bool)
    yy,xx=np.where(a)
    im=Image.fromarray(a[yy.min():yy.max()+1,xx.min():xx.max()+1].astype(np.uint8)*255)
    im=im.rotate(float(rng.uniform(-180,180)),resample=Image.Resampling.NEAREST,expand=True)
    box=im.getbbox()
    if box is None:return
    im=im.crop(box)
    size=int(rng.integers(120,209))
    im=im.resize(tuple(max(2,round(n*size/max(im.size))) for n in im.size),Image.Resampling.BILINEAR)
    center=skeletonize(np.array(im)>38)
    if center.sum()<45:return
    y,x=[int(rng.integers(18,257-18-n)) for n in center.shape]
    grid=np.zeros((256,256),bool)
    grid[y:y+center.shape[0],x:x+center.shape[1]]=center
    return grid
def laminate(x,center,rad,alpha,gen):
    d=ndi.distance_transform_edt(~center).astype('float32')
    clean=d<=rad*.76
    soft=ndi.gaussian_filter(gen.normal(size=d.shape).astype('float32'),4)
    tex=1+.14*np.clip(soft/max(float(soft.std()),.001),-2,2)
    shape=np.exp(-.5*(d/(rad*.93))**2)
    shape[d>rad*3.5]=0.
    rgb=x.astype('float32')*(1.-alpha*shape*tex)[...,None]
    y=np.rint(np.clip(rgb,0,255)).astype('uint8')
    return y,clean
def build(tx,tid,masks,mids,K=64,backgrounds=None):
    assert len(tid)==len(tx) and len(tx)>=K and K%16==0
    order=perm(tid,'scene')[:K] if backgrounds is None else backgrounds
    assert len(order)==K
    owners=[i for i in perm(mids,'source') if masks[i].any()]
    trials=[(r,a) for r in R for a in ALPHA]*(K//16)
    rng=np.random.default_rng(41683)
    rng.shuffle(trials)
    j=0
    records=[]
    for n,(idx,(r,a)) in enumerate(zip(order,trials)):
        center=None
        for _ in range(256):
            k=owners[j%len(owners)]
            gen=np.random.default_rng(23627+j); j+=1
            center=draw(masks[k],gen)
            if center is not None:break
        if center is None:raise ValueError('no probe')
        y,c=laminate(tx[idx],center,r,a,gen)
        records.append(dict(base=tx[idx],probe=y,i=idx,mask=k,uid=tid[idx],origin=mids[k],core=c,
                          width=r,alpha=a,seed=23626+j))
    return records

def score_features(net,x,full=True):
    q=(sc.multiscale(net,x)/5).clamp(-5,5)
    g=x.mean(1,True)
    raw=[q,q.amax(1,True),sc.smooth(q,5),sc.smooth(q,13)]
    if full:
        ctx=sc.smooth(g,31)
        sd=(sc.smooth(g*g,31)-ctx.square()).clamp_min(.0004).sqrt()
        raw.extend([(g-.5)*4,(ctx-g)*6,((ctx-g)/sd).clamp(-6,6),sd*10])
        for r in (2,4,8,16):
            v,e=sc.profiles(x,r)
            raw.extend([v*6,e*4,(v/sd).clamp(-6,6),sc.smooth(v,r//2*2+1)*8])
    return torch.cat(raw,1)
def tensors(x):return m.image_tensor(x,'cuda')
def prepnet(state):
    net=m.model()
    net.load_state_dict(state,strict=True)
    net.cuda().eval().requires_grad_(False)
    return net
@torch.no_grad()
def extract(net,x,mask,n,seed,fn=score_features,batch=8):
    """Sample a fixed number of native and core pixels per scene, paired across views."""
    gen=np.random.default_rng(seed)
    result=[]
    for i in range(0,len(x),batch):
        vals=fn(net,tensors(x[i:i+batch]))
        b=len(vals)
        idx=np.stack([gen.choice(np.flatnonzero(c.ravel()),n,replace=True) for c in mask[i:i+b]])
        res=vals.flatten(2).transpose(1,2)[torch.arange(b,device='cuda')[:,None],torch.as_tensor(idx,device='cuda')]
        result.append(res)
    return torch.cat(result)
@torch.no_grad()
def natural(net,xy,ids,n=128,fn=score_features):
    """Positive and mixed ordinary/hard negatives of labeled source images."""
    x,y=xy
    keep=[i for i in perm(ids,'label') if y[i].any()][:128]
    x=x[keep];y=y[keep]
    fg=extract(net,x,y,n,1919,fn)
    bg=extract(net,x,~y,n*8,2783,fn)
    hard=bg[:,:,0].topk(n//2,dim=1).indices
    bg=torch.cat([bg[:,:n//2],bg[torch.arange(len(bg),device='cuda')[:,None],hard]],1)
    return fg,bg
@torch.no_grad()
def paired(net,bank,n=128,fn=score_features):
    arr=lambda k:np.stack([v[k] for v in bank])
    x,y,c=map(arr,['base','probe','core'])
    return extract(net,y,c,n,7751,fn),extract(net,x,c,n,7751,fn)

def fit(source,probe,arm,seed=0,idx=None,*,steps=240):
    """Frozen low-dimensional head. Train on equal two-view marginals in the three pair variants."""
    torch.manual_seed(14286+seed)
    (a,b),(p,n)=source,probe
    if idx is not None:
        a,b,p,n=[v[...,idx] for v in (a,b,p,n)]
    a,b,p,n=[v.flatten(0,1).detach() for v in (a,b,p,n)]
    dev=a.device
    if arm=='derange':
        n=n.roll(shifts=len(n)//2,dims=0)
    net=torch.nn.Sequential(torch.nn.Linear(a.shape[1],32),torch.nn.SiLU(),torch.nn.Linear(32,1)).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=.01,weight_decay=.01)
    end=[]
    for j in range(steps):
        opt.zero_grad(set_to_none=True)
        pa,nb,pt,nt=net(torch.cat([a,b,p,n])).squeeze(1).split([len(a),len(b),len(p),len(n)])
        loss=F.softplus(-pa).mean()+F.softplus(nb).mean()
        if arm=='h':term=F.softplus(nt).mean()
        elif arm=='source':term=0
        elif arm=='absolute':term=(F.softplus(-pt)+F.softplus(nt)).mean()
        elif arm in ['link','derange']:term=2*F.softplus(nt-pt).mean()
        else:raise ValueError(arm)
        total=loss+term
        total.backward()
        opt.step()
        if j in (0,steps-1):end.append(float(total.detach()))
    if not np.isfinite(end).all():raise ValueError('training divergence')
    return net.eval(),idx,end
@torch.no_grad()
def validate(net,xy,heads,fn=score_features,batch=8):
    x,y=xy
    tags=list(heads)
    ps=[]
    for i in range(0,len(x),batch):
        f=fn(net,tensors(x[i:i+batch])).permute(0,2,3,1).contiguous()
        vals=[]
        for name in tags:
            head,ind,_=heads[name]
            vals.append(head(f[...,ind] if ind is not None else f)[...,0])
        ps.append(torch.stack(vals,1).cpu().numpy())
    allpred=np.concatenate(ps)
    return {t:it.at_fpr_fast(y,allpred[:,j])['recall_at_fpr_1pct'] for j,t in enumerate(tags)}
def pilot(C,path,progress,arms=('source','h','absolute','derange','link'),fn=score_features):
    res={}
    for route,d in C.items():
        progress.update(stage='prepare',route=route)
        anchors.setup(0)
        net=prepnet(d['state'])
        bank=build(d['tx'],d['tid'],d['xy'][1],d['ids'])
        ss=natural(net,d['xy'],d['ids'],fn=fn)
        pr=paired(net,bank,fn=fn)
        heads={}
        for branch,idx in [('cnn',list(range(10))),('all',None)]:
            for arm in arms:
                name=branch+'_'+arm
                progress.update(stage='training',arm=name)
                heads[name]=fit(ss,pr,arm,idx=idx)
        progress.update(stage='score')
        res[str(route)]={part:validate(net,d[part],heads,fn=fn) for part in ('sv','tv')}
        Path(path).write_text(json.dumps(res,indent=2))
    progress.update(stage='done')
    return res
