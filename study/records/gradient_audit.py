"""Separate *post-fit* reference diagnostic for teacher mask contamination.
An all-zero BCE term alone, evaluated at the initial source model. The comparator
differs only by replacing its target labels with the existing masks in the same
domain V. No training, optimizer, model storage, target-test data or prediction
changes. Does not describe an actual AdamW trajectory. Requires CUDA.
"""
import sys,io,time,csv
from pathlib import Path
import torch,numpy as np
from torch.nn import functional as F
from PIL import Image
def relation(a,b):
    # a=unlabeled zero-target gradient, b=reference gradient.
    a,b=a.double(),b.double()
    aa=a.dot(a).item();bb=b.dot(b).item();ab=a.dot(b).item()
    tol=1.e-12
    return dict(norm_zero=aa**.5,norm_reference=bb**.5,inner_product=ab,
        direction=(ab/(aa*bb)**.5) if min(aa,bb)>0 else None,
        rel_error=((a-b).norm().item()/bb**.5) if bb>0 else None,
        reversal=(int(ab<0) if min(aa,bb)>0 else None),
        boundary=(aa/(aa-ab)) if aa>0 and ab<0 else None)
def audit(net,x,y,v,batch=8,device='cuda'):
    assert x.shape[:3]==v.shape==y.shape and x.shape[3]==3 and v.dtype==y.dtype==np.bool_
    net.eval().requires_grad_(True)
    params=list(net.parameters());assert params[-1].numel()==1
    n=int(v.sum())
    gt=int(y.sum());err=int((v&y).sum())
    zrec=dict(available=bool(n),n=len(x),V=n,Y=gt,YV=err,missed=err/gt if gt>0 else None)
    if not n:return zrec
    g0=[torch.zeros_like(a) for a in params];g1=[torch.zeros_like(a) for a in params]
    score=score_true=0
    # Full-bank denominator. Streams of eight for memory. Both gradients share the same logits.
    for i in range(0,len(x),batch):
        xx=torch.as_tensor(x[i:i+batch],device=device).permute(0,3,1,2).contiguous().float().div_(255.)
        inside=torch.as_tensor(v[i:i+batch],device=device)
        positive=torch.as_tensor(y[i:i+batch],device=device)
        z=net(xx)[:,0]
        p=z.detach().sigmoid().double()
        score+=(inside*p).sum().item()
        score_true+=((inside&positive)*p).sum().item()
        zero=(F.softplus(z)*inside).sum()*(.08/n)
        known=(F.binary_cross_entropy_with_logits(z,positive.float(),reduction='none')*inside).sum()*(.08/n)
        for buf,loss,retain in [(g0,zero,True),(g1,known,False)]:
            gs=torch.autograd.grad(loss,params,retain_graph=retain,allow_unused=True)
            for total,g in zip(buf,gs,strict=True):
                if g is not None:total.add_(g.detach())
    f=lambda a:torch.cat([r.ravel() for r in a])
    rec=relation(f(g0),f(g1))
    b0=.08*score/n;b1=.08*(score-err)/n
    delta=max(abs(b0-g0[-1].item()),abs(b1-g1[-1].item()))
    assert delta<2.e-6
    return dict(**zrec,contamination=err/n,p_mean=score/n,
          score_share_on_crack=score_true/score if score else None,
          bias_zero=b0,bias_ref=b1,bias_gap=.08*err/n,
          bias_reversal=int(b0>0>b1),max_bias_error=delta,**rec)
def validate():
    # Check on an analytically solvable single offset with exact declared reference.
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__();self.offset=torch.nn.Parameter(torch.tensor(-4.))
        def forward(self,x):return x[:,:1]*0.+self.offset
    n=64;x=np.zeros((n,10,10,3),np.uint8);v=np.ones((n,10,10),bool);y=np.zeros_like(v)
    for m in (0,1,2,10,100):
        y.reshape(n,-1)[:,:m]=True
        q=audit(Toy(),x,y,v,13,'cpu')
        assert q['reversal']==q['bias_reversal']==int(m>=2)
        assert abs(q['bias_gap']-.08*m/100)<1e-9
        assert abs(q['score_share_on_crack']-m/100)<1.e-10
        if m>=2:assert abs(q['boundary']-(1/(1+np.exp(4)))/(m/100))<1e-5
    assert not audit(Toy(),x,y,~v,device='cpu')['available']
    print('closed-form gradient, full denominator and empty-domain tests passed')
def run(core,part,models,out,branch):
    sys.path.insert(0,str(core))
    import material as m,anchors,matrix,trainlab as tl,ruler
    from protocol_checks import fingerprint
    assert branch in ('A','B')
    assert (models/'design_lock.json').is_file()
    out=out/branch;out.mkdir(exist_ok=True,parents=True)
    for s in m.D:
        for t in m.D:
            if s!=t:assert (tl.route(models,branch,s,t)/'complete.json').is_file()
    f,z=m.open_archive(part)
    with f,z:
        for t in m.D:
            rr={r['sample_id']:r for r in matrix.getrows(z,t,'train')}
            for s in m.D:
                if s==t:continue
                p=out/(s+'_to_'+t+'.json')
                if p.exists():continue
                src=tl.route(models,branch,s,t)
                reports=[]
                for layout,arm in [('rank','H'),('probe_H','probe_H')]:
                    if arm=='probe_H' and branch!='A':continue
                    if not (src/(layout+'.npz')).exists():
                        assert tl.read(src/'complete.json')['errors'][layout]
                        reports.append(dict(arm=arm,available=False,reason='no eligible bank'));continue
                    with np.load(src/(layout+'.npz'),allow_pickle=False) as u:
                        keys=u['bgid'].tolist()
                        v=np.unpackbits(u['placement'],axis=2).astype(bool)
                    assert len(keys)==64 and v.shape==(64,256,256)
                    x,y=m.arr(z,[rr[k] for k in keys],need_mask=True)
                    for seed in (0,1,2):
                        anchors.setup(seed)
                        doc=tl.read(src/arm/(str(seed)+'.json'))
                        assert not doc['failure']
                        ck=tl.get_state(models,doc['anchor'])
                        model=ruler.prepnet(ck)
                        result=audit(model,x,y,v)
                        reports.append(dict(arm=arm,source=s,target=t,branch=branch,seed=seed,unique=len(set(keys)),
                            state=doc['anchor'],mask_sha=fingerprint(src/(layout+'.npz')),**result))
                        del ck,model
                tl.dump(p,dict(script=fingerprint(__file__),records=reports))
                print(branch,s,t,'complete',flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:validate()
    else:run(*map(Path,sys.argv[1:5]),sys.argv[5])
