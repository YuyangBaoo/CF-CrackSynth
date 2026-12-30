"""Spatial correspondence controls. All comparisons here are post hoc.
Run from the research workspace with the link_control and core modules.
Use the same input archive (or rebuilt portable tree) and fixed control banks.
"""
import sys,json,hashlib,time,itertools,os
from pathlib import Path
import numpy as np
ROOT=Path(sys.argv[1]).resolve()
HERE=Path(__file__).resolve().parent
for d in (ROOT,ROOT/'core'):
    if d.is_dir():sys.path.insert(0,str(d))
import torch,anchors,link_control as lc,material as m,matrix,trainlab as tl,scenes,scorelab as sl,fastscore as fs,ruler
ORIGINAL=lc.special
U,V=lc.ORIGINAL
W='within'
C='centered'
L='local'
NEW=(C,L)
OUT=HERE/'spatial'
def group(x,side=16):
    """One group per square. Pixel order is immaterial within a group."""
    n,k,h,w=x.shape
    assert k==1 and not h%side and not w%side
    return x.reshape(n,h//side,side,w//side,side).permute(0,1,3,2,4).reshape(-1,side,side)
def marginal(q,p,mask,hinge,local):
    if local:q,p,mask=(group(x)for x in (q,p,mask))
    return lc.independent(q,p,mask,hinge,True)
def spatial(net,im,roi,arm):
    if arm not in NEW:return ORIGINAL(net,im,roi,arm)
    import torch.nn.functional as F
    v,c,a,h=[roi[k] for k in ('placement','core','support','edge')]
    def view(i):return im[:,i].permute(0,3,1,2).contiguous().float()/255.
    z=net(view(0))
    w=v.float()*(1.+h.float())
    zero=.08*(F.softplus(z)*w).sum()/w.sum().clamp_min(1)
    zp=net(view(1))
    base=.20*anchors.seg(zp,c.float(),v|c)+zero
    q,p=z.sigmoid(),zp.sigmoid()
    out=v&~a
    null=marginal(q,p,out,False,arm==L)+marginal(q,p,c,True,arm==L)
    if arm==L:return base+.03*null
    return base+.03*(lc.same(q,p,out,False)+lc.same(q,p,c,True)-null)

def fit(initial,replay,bank,seed,arm):
    assert lc.special is ORIGINAL
    lc.special=spatial
    try:return lc.update(initial,replay,bank,seed,arm)
    finally:lc.special=ORIGINAL

def verify(device):
    # Compare the value and both derivatives against enumerating the product
    # within each square, including empty blocks and ties on either margin.
    torch.manual_seed(2029)
    n=0;err=0.
    for mode,hinge,side in itertools.product(range(6),(True,False),(2,4)):
        x=torch.rand((3,1,8,8),device=device,dtype=torch.float64)
        y=torch.rand_like(x)
        v=(torch.rand_like(x)>.4)
        if mode==0:v[:]=False
        if mode==1:v[:]=True
        if mode==2:v[:]=False;v[0,0,-1,-1]=True
        if mode==3:y=x+(.2 if hinge else 0.)
        if mode==4:x=(x*4).round()/4.;y=(y*4).round()/4.
        if mode==5:v[1]=False
        x.requires_grad_();y.requires_grad_()
        actual=lc.independent(group(x,side),group(y,side),group(v,side),hinge,True)
        want=x.sum()*0.+y.sum()*0.
        for i,r,c in itertools.product(range(3),range(0,8,side),range(0,8,side)):
            slc=np.s_[i,0,r:r+side,c:c+side]
            a=x[slc][v[slc]];b=y[slc][v[slc]]
            if len(a):
                d=torch.relu(a[:,None]+.2-b[None,:]) if hinge else torch.abs(a[:,None]-b[None,:])
                want=want+d.sum()/len(a)
        want=want/(v.sum()+1.e-6)
        da=torch.autograd.grad(actual,(x,y));dw=torch.autograd.grad(want,(x,y))
        e=max(float(abs((actual-want).detach())),*(float((a-b).abs().max()) for a,b in zip(da,dw)))
        assert e<1.e-12
        err=max(err,e);n+=1
    # Enumerate all y permutations under fixed x. A row and column shift
    # arbitrary in each pixel leaves the centered loss invariant.
    a=torch.tensor([.1,.1,.4,.7,.8],dtype=torch.float64,device=device)
    b=torch.tensor([.6,.1,.2,.9,.3],dtype=torch.float64,device=device)
    idx=torch.tensor(list(itertools.permutations(range(len(a)))),device=device)
    for h in (0,1):
        raw=torch.relu(a[:,None]+.2-b[None,:]) if h else (a[:,None]-b[None,:]).abs()
        centered=[]
        for cost in (raw,raw+a[:,None]**2+2*b[None,:]):
            mean=cost[torch.arange(len(a),device=device),idx].mean(1)
            centered.append(mean-cost.mean())
        assert abs(float(centered[0].mean()))<1.e-12 and float(abs(centered[0]-centered[1]).max())<1.e-12
    return dict(groups_tested=n,device=device,maximum_error=err,permutations=len(idx),terms=2,within_checks=lc.check(device))
def plan():
    return dict(analysis='Post hoc objective diagnostics. All 20 historical directions under each of A and B, then DeepCrack and the original CiF photographs with A, as available. No adjustment to selected settings or confirmatory tests.',
        factor='U, W (within), C (centered), V (paired) form a 2 x 2 contrast of adding the within-image marginal and the centered residual. C adds 0.03 times paired minus within. Subtraction is performed within a minibatch. Both views receive gradients.',
        local='L is the expected penalty when restricting permutations further to non-overlapping 16 by 16 squares of the training grid. Each validity set is permuted separately and global denominators are unchanged.',
        estimands=['V-U','W-U','C-U','V-W','V-C','V-W-C+U','V-local','local-W'],
        metrics='R1 (recall at 1 percent pixel FPR), precision and AP. Equal means over 3 seeds, then directions. Report all controls irrespective of sign.',
        script=lc.sha(__file__),link_control=lc.sha(lc.__file__))
def score(state,test):
    net=ruler.prepnet(state)
    p=m.predict(net,test['rgb'],batch=8)
    return fs.metrics(test['y'],p)
def run(mode,archive):
    assert mode in ('pilot','run')
    pilot=mode=='pilot'
    tl.dump(OUT/'plan.json',plan())
    commit=lc.sha(OUT/'plan.json')
    if pilot:
        tl.dump(OUT/'checks.json',[verify(d) for d in ['cpu','cuda']])
    else:
        check=tl.read(OUT/'pilot.json')
        assert check['plan']==commit and len(check['files'])==1
        assert all(lc.sha(OUT/k)==h for k,h in check['files'].items())
    raw,z=m.open_archive(archive)
    rgb={};tests={};done={};start=time.monotonic()
    with raw,z:
        for branch,s in itertools.product(['A'] if pilot else ['A','B'],m.D[:1] if pilot else m.D):
            anchors.setup(0)
            ids,xy=matrix.samples(z,s,labeled=True)
            pre=matrix.anchors_for(z,s,branch,ROOT/'A')
            replay,_=matrix.replay_source(z,xy,branch,64)
            for t in (m.D[1:2] if pilot else m.D):
                if t==s:continue
                if t not in rgb:rgb[t]=matrix.samples(z,t)
                tid,tx=rgb[t]
                anchors.setup(0)
                bank,log=scenes.bank(tx,tid,xy[1],ids,pre,K=64,random_order=False)
                log['summary']=scenes.summary(bank,log,64)
                assert log==tl.read(tl.route(ROOT/'models',branch,s,t)/'rank.json')
                for i in range(1 if pilot else 3):
                    file=tl.route(OUT,branch,s,t)/(str(i)+'.json')
                    ref=tl.route(ROOT/'links',branch,s,t)/file.name
                    old=tl.read(ref)
                    note=dict(source=s,target=t,branch=branch,seed=i,anchor=anchors.state_hash(pre[i]),bank=log['digest'],original=lc.sha(ref),plan=commit)
                    assert all(note[k]==old[k] for k in ('source','target','branch','seed','anchor','bank'))
                    isp=(branch,s,t,i)==('A',m.D[0],m.D[1],0)
                    if not file.exists():
                        assert isp==pilot
                        models={};meta={};records={}
                        for a in ((U,V,W) if pilot else ())+NEW:
                            state,info=fit(pre[i],replay,bank,i,a)
                            assert info['sha256']==anchors.state_hash(state)
                            if a not in NEW:
                                base=old['records'][a]['training']
                                assert all(info[j]==base[j] for j in ('loss','sha256'))
                            if pilot:print('fit',a,info['sha256'][:12],round(info['seconds'],2),flush=True)
                            models[a]=state;meta[a]=info
                        if t not in tests:tests[t]=sl.items(z,t,'test')
                        for a,state in models.items():
                            metrics=score(state,tests[t])
                            if a not in NEW:assert metrics==old['records'][a]['score']
                            records[a]=dict(training=meta[a],score=metrics)
                        tl.dump(file,dict(**note,pilot=isp,records=records))
                        del models,state
                    v=tl.read(file)
                    assert all(note[k]==v[k] for k in note) and v['pilot']==isp
                    done[file.relative_to(OUT).as_posix()]=lc.sha(file)
                    print('verified',len(done),branch,s,t,i,round(time.monotonic()-start,2),flush=True)
                del bank
    assert len(done)==(1 if pilot else 120)
    tl.dump(OUT/(mode+'.json'),dict(plan=commit,files=done))
if __name__=='__main__':
    assert __debug__
    run(sys.argv[2],Path(sys.argv[3]))
