"""Historical validation-only controls for scale mismatch, no training."""
import torch, numpy as np,json
import torch.nn.functional as F
import material as m, intervention as it
from pathlib import Path
def smooth(x,k):
    if k<=1:return x
    h=k//2
    return F.avg_pool2d(F.avg_pool2d(F.pad(x,(h,h,h,h),mode='reflect'),(1,k),1),(k,1),1)
def profiles(x,r=3):
    # symmetric bilateral dark valleys, four directions
    g=x.mean(1,True)
    g=smooth(g,max(1,2*(r//4)+1))
    q=round(.70710678*r)
    h,w=g.shape[-2:]
    y=F.pad(g,(r,r,r,r),mode='reflect')
    def shift(a,b):return y[:,:,r+a:r+a+h,r+b:r+b+w]
    vs,es=[],[]
    for i,j in [(0,r),(r,0),(q,q),(q,-q)]:
        a=shift(i,j);b=shift(-i,-j)
        vs.append(torch.minimum(a,b)-g)
        es.append((a-b).abs())
    return torch.cat(vs,1).amax(1,keepdim=True),torch.cat(es,1).amax(1,keepdim=True)
def multiscale(net,x):
    zs=[]
    for n in (256,128,64):
        q=net(F.interpolate(x,(n,n),mode='area') if n<256 else x)
        zs.append(F.interpolate(q,size=(256,256),mode='bilinear',align_corners=False))
    return torch.cat(zs,1)
def coarse(x):
    g=x.mean(1,True)
    p=torch.cat([profiles(x,i)[0] for i in [2,4,8,16]],1)
    val=p.amax(1,True)
    context=smooth(g,31)
    denom=(smooth(g*g,31)-context.square()).clamp_min(.0004).sqrt()
    norm=val/denom
    return torch.cat([1-g,val,norm,smooth(norm,3),(context-g)/denom],1)
@torch.no_grad()
def quick(state,xy):
    x,y=xy
    net=m.model()
    net.load_state_dict(state,strict=True)
    net.cuda().eval()
    tags=['raw','half','quarter','max3','intensity','valley','valley_norm','smooth_norm','contrast']
    ps=[]
    for i in range(0,len(x),8):
        ten=m.image_tensor(x[i:i+8],'cuda')
        q=multiscale(net,ten)
        pred=torch.cat([q,q.amax(1,True),coarse(ten)],1)
        ps.append(pred.cpu().numpy())
    p=np.concatenate(ps)
    return {t:it.at_fpr_fast(y,p[:,j])['recall_at_fpr_1pct'] for j,t in enumerate(tags)}
def run(C,out):
    r={str(i):{part:quick(d['state'],d[part]) for part in ('sv','tv')} for i,d in C.items()}
    Path(out).write_text(json.dumps(r,indent=2))
    return r
