"""Separate an extra segmentation pass from an edited image and a positive mask.
Retrospective historical diagnostic only. Use the same bank, source streams,
optimizer, calibration and scoring as the existing E and U records.
"""
from pathlib import Path
import sys,hashlib,itertools,json,time,datetime
from link_control import evaluate
E,U='H_edge','v6_unlinked'
ORIGINAL=(E,U)
NEW=('repeat','image_only','label_only')
ALL=ORIGINAL+NEW
CODES={'repeat':(0,0),'image_only':(1,0),'label_only':(0,1),U:(1,1)}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def special(net,im,roi,arm):
    import torch
    import torch.nn.functional as F
    import anchors
    assert arm in ALL
    v,c,h=[roi[k] for k in ('placement','core','edge')]
    def view(i):return im[:,i].permute(0,3,1,2).contiguous().float()/255.
    z=net(view(0))
    w=v.float()*(1.+h.float())
    zero=.08*(F.softplus(z)*w).sum()/w.sum().clamp_min(1)
    if arm==E:return zero
    edit,label=CODES[arm]
    # Make the full second forward pass even when the extra image is native.
    zp=net(view(edit))
    y=c.float() if label else torch.zeros_like(c,dtype=torch.float)
    return .20*anchors.seg(zp,y,v|c)+zero

def contrast(z0,z1,c,v):
    """Direct double differences and the pointwise expression at fixed logits."""
    import torch
    import torch.nn.functional as F
    assert z0.shape==z1.shape==c.shape==v.shape
    n=int(c.sum());k=int(v.sum())
    assert k>=n>0 and not bool((c&~v).any())
    zero=torch.zeros_like(z0)
    def bce(z,y):return F.binary_cross_entropy_with_logits(z,y,pos_weight=z.new_tensor([1.15]),reduction='none')[v].mean()
    delta=(bce(z1,c.double())-bce(z1,zero))-(bce(z0,c.double())-bce(z0,zero))
    x=z0[c];y=z1[c]
    def gap(z):
        u=torch.zeros_like(z)
        return 1.15*torch.logaddexp(-z,u)-torch.logaddexp(z,u)
    vals=gap(y)-gap(x)
    dv=y-x
    point=vals.sum()/k
    with torch.no_grad():
        assert torch.all(dv*vals<=1.e-11)
        assert torch.all(vals.abs()+1.e-11>=dv.abs())
        assert torch.all(vals.abs()<=1.15*dv.abs()+1.e-11)
        err=float((point-delta).abs())
        assert err<1.e-11,err
    return point,delta,dict(core=n,valid=k,bce=float(delta.detach()),identity=float(point.detach()),
                      per_core=float(vals.detach().mean()),lift=float(dv.detach().mean()),
                      above=int((dv.detach()>0).sum()),err=err)
def check(device):
    import torch
    torch.manual_seed(9187)
    grid=torch.tensor([-100.,-20.,-2.,-0.25,0.,.5,3.,20.,100.],device=device,dtype=torch.float64)
    n=len(grid)
    z0=grid[:,None].expand(n,n).contiguous().requires_grad_(True)
    z1=grid[None,:].expand(n,n).contiguous().requires_grad_(True)
    err=0.;grad=0.
    for j in range(10):
        c=torch.ones_like(z0,dtype=torch.bool) if not j else torch.rand_like(z0)<.33
        v=c|(torch.rand_like(z0)<.44)
        a,b,r=contrast(z0,z1,c,v)
        ga=torch.autograd.grad(a,(z0,z1));gb=torch.autograd.grad(b,(z0,z1))
        err=max(err,r['err'])
        grad=max(grad,*(float((x-y).abs().max())for x,y in zip(ga,gb)))
        assert grad<1.e-12
    print('checked identity',device,n*n,'pairs on ten masks',err,grad,flush=True)
    return dict(device=device,grid=n*n,masks=10,err=err,grad=grad)

def losses_on_bank(state,bank):
    import torch,material as m,intervention as it
    net=m.model();net.load_state_dict(state,strict=True)
    net.to('cuda').eval()
    assert len(bank)==64
    rows=[]
    with torch.no_grad():
        for j in range(0,64,8):
            im,roi=it.collate(bank[j:j+8],'cuda')
            def logit(i):return net(im[:,i].permute(0,3,1,2).contiguous().float()/255.).double()
            q,p=logit(0),logit(1)
            c,v,support=[roi[k].bool()for k in ('core','placement','support')]
            assert not (c&~support).any() and not (support&~v).any()
            _,_,r=contrast(q,p,c,v)
            rows.append(dict(group=j//8,**r))
    return rows

def update(initial,source,bank,seed,arm):
    # Original optimizer, initialization, streams, running statistics and updates.
    # Reference arms must recover their original weight hashes in the pilot.
    import numpy as np,torch,material as m,anchors,intervention as it
    anchors.setup(seed)
    net=m.model()
    net.load_state_dict(initial,strict=True)
    net.to('cuda').train()
    for layer in net.modules():
        if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm):layer.eval()
    opt=torch.optim.AdamW(net.parameters(),lr=.00005,weight_decay=.01)
    X,Y=anchors.data_tensors(*source,'cuda')
    sx=it.epochs(len(X),800,50007+seed).reshape(100,8)
    tx=it.epochs(len(bank),800,70211+seed).reshape(100,8)
    XX,MM=it.collate(bank,'cuda')
    history=[]
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    t0=time.monotonic()
    for step,ii in enumerate(sx):
        ix=torch.as_tensor(ii,device='cuda')
        opt.zero_grad(set_to_none=True)
        loss=anchors.seg(net(X.index_select(0,ix)),Y.index_select(0,ix))
        jj=torch.as_tensor(tx[step],device='cuda')
        im=XX.index_select(0,jj)
        roi={k:r.index_select(0,jj) for k,r in MM.items()}
        loss=loss+special(net,im,roi,arm)
        loss.backward()
        opt.step()
        history.append(loss.detach())
    mean=float(torch.stack(history).mean())
    elapsed=time.monotonic()-t0
    if not np.isfinite(mean):raise FloatingPointError('invalid training loss')
    ret=anchors.cp(net)
    bn=[k for k in ret if k.endswith(('running_mean','running_var','num_batches_tracked'))]
    assert bn and all(torch.equal(ret[k],initial[k]) for k in bn)
    result=it.fused(initial,ret,1)
    assert anchors.state_hash(result)==anchors.state_hash(ret)
    return result,dict(seed=seed,arm=arm,cap=len(bank),updates=100,lr=.00005,batch=8,seconds=elapsed,
              loss=mean,bn_buffers=len(bn),sha256=anchors.state_hash(result),peak_gib=torch.cuda.max_memory_allocated()/2**30)

def plan():
    return dict(hypothesis='Retrospective check of the extra pass confound, made after the link analysis. No tuning, release selection, external input or new independent claim.',
        original=list(ORIGINAL),extra=list(NEW),branches=['A','B'],batch=8,
        codes={k:list(v)for k,v in CODES.items()},design='Keep E. Add a second supervised forward pass with fixed 0.20 weight and V union C support. First bit edits RGB, second bit labels the core. Off-diagonal cells are intentionally inconsistent stress tests. Repeat uses native RGB and zero foreground.',
        question='At the same forward and loss budget, how much R1 difference remains between a labeled insertion and an extra native zero-label pass?',
        primary='U minus repeat, separately for A and B. Compare repeat to E and U to E. Also decompose V6 minus H in four terms, retaining existing H, E, U, V6 records.',
        secondary='Image only minus repeat, label only minus repeat, the double difference U minus image_only minus label_only plus repeat. The last is an outcome-scale interaction only. Report all cells for threshold precision, AP, overlap and R1.',
        fixed='At fixed E and U outputs on the 64 bank records, test the weighted BCE interaction identity. Average eight groups equally, then three fits and 20 directions. No causal claim about the full training effect from the BCE term.',
        checks='Before expansion, both branch pilots must reproduce E and U parameters and all stored metrics. Require finite losses, identical bank, 100 updates, fixed calibration and verified identity on CPU and CUDA. Retain both pilots once.',
        code=sha(__file__),scoring_code=sha(Path(__file__).with_name('link_control.py')))

def run(mode,archive,anchor,base,dev,out,original):
    import numpy as np,anchors,material as m,matrix,trainlab as tl,scenes,scorelab as sl
    assert mode in ['pilot','run'];pilot=mode=='pilot'
    import torch
    torch.cuda.set_per_process_memory_fraction(min(1.,5.8*1024**3/torch.cuda.get_device_properties(0).total_memory))
    design=matrix.readlock(dev)
    assert design['cap']==64 and design['rho']==1
    tl.dump(out/'plan.json',plan())
    commit=sha(out/'plan.json')
    if not pilot:
        check_p=tl.read(out/'pilot.json')
        assert check_p['plan']==commit and len(check_p['files'])==2
        assert all(sha(out/k)==h for k,h in check_p['files'].items())
    else:
        checks=[check(d) for d in ('cpu','cuda')]
        tl.dump(out/'tests.json',checks)
    raw,z=m.open_archive(archive)
    checked={};rgb={};test={};cals={};t0=time.monotonic()
    with raw,z:
        for b,s in itertools.product(('A','B'),m.D[:1] if pilot else m.D):
            anchors.setup(0)
            ids,xy=matrix.samples(z,s,labeled=True)
            pre=matrix.anchors_for(z,s,b,anchor)
            weights={i:anchors.state_hash(ck) for i,ck in pre.items()}
            replay,csf=matrix.replay_source(z,xy,b,64)
            for t in (m.D[1:2] if pilot else m.D):
                if t==s:continue
                ref=tl.route(base,b,s,t)
                regime=tl.read(ref/'design.json')
                if t not in rgb:rgb[t]=matrix.samples(z,t)
                tid,tx=rgb[t]
                assert not set(ids)&set(tid)
                assert regime==json.loads(json.dumps(dict(branch=b,source=s,target=t,selection=design,
                    source_ids=scenes.ids_digest(ids),target_ids=scenes.ids_digest(tid),
                    ranker=weights[1],teacher=weights[0],replay_csf=csf)))
                anchors.setup(0)
                bank,log=scenes.bank(tx,tid,xy[1],ids,pre,K=64,random_order=False)
                log['summary']=scenes.summary(bank,log,64)
                assert tl.read(ref/'rank.json')==log and log['summary']['outside_motion_pixels']==0
                for i in range(1 if pilot else 3):
                    dest=tl.route(out,b,s,t)/(str(i)+'.json')
                    key=dest.relative_to(out).as_posix()
                    note=dict(branch=b,source=s,target=t,seed=i,anchor=weights[i],bank=log['digest'],
                              design=sha(ref/'design.json'),plan=commit)
                    ispilot=(s,t,i)==(m.D[0],m.D[1],0)
                    if not dest.exists():
                        assert pilot==ispilot
                        # Only this record's five candidate states occupy temporary space.
                        # All fits and training-only diagnostics precede this record's evaluation.
                        trained={};endpoints={};info={}
                        train_start=utc()
                        for a in ALL:
                            if a in ORIGINAL and not pilot:
                                old=tl.read(ref/a/(str(i)+'.json'))
                                assert old['bank']==note['bank'] and old['anchor']==weights[i] and old['failure'] is None
                                state=tl.get_state(base,old['model']);meta=old['training']
                            else:
                                state,meta=update(pre[i],replay,bank,i,a)
                                if a in ORIGINAL:
                                    old=tl.read(ref/a/(str(i)+'.json'))
                                    assert old['model']==meta['sha256'] and old['training']['loss']==meta['loss']
                            assert meta['sha256']==anchors.state_hash(state)
                            if a in ORIGINAL:endpoints[a]=losses_on_bank(state,bank)
                            if pilot:print('pilot fit',b,a,meta['sha256'][:13],round(meta['seconds'],2),flush=True)
                            trained[a]=state;info[a]=meta
                        cutoff=utc()
                        if t not in test:test[t]=sl.items(z,t,'test')
                        if s not in cals:cals[s]=sl.calibration(z,s)
                        records={}
                        for a in ALL:
                            scores=evaluate(trained[a],a,i,test[t],cals[s])
                            if a in ORIGINAL:
                                refscore=tl.read(tl.route(original,b,s,t)/(a+'_'+str(i)+'.json'))
                                assert refscore['model']==info[a]['sha256']
                                assert all(refscore[k]==scores[k] for k in ['cal','operating','score'])
                                assert all(refscore['structure'][k]==v for k,v in scores['structure'].items())
                            records[a]=dict(training=info[a],**scores)
                        tl.dump(dest,dict(**note,start=train_start,cutoff=cutoff,finished=utc(),checks=endpoints,
                                     pilot=pilot,records=records))
                        del trained,state
                    rec=tl.read(dest)
                    assert all(rec[k]==v for k,v in note.items()) and rec['pilot']==ispilot
                    assert set(rec['records'])==set(ALL)
                    checked[key]=sha(dest)
                    print('verified',len(checked),b,s,t,i,'s',round(time.monotonic()-t0,2),flush=True)
                del bank
    assert len(checked)==(2 if pilot else 120)
    if not (out/(mode+'.json')).exists():
        tl.dump(out/(mode+'.json'),dict(plan=commit,utc=utc(),files=checked))
if __name__=='__main__':
    if not __debug__:raise ValueError('enable assertions')
    if sys.argv[1]=='test':
        for d in sys.argv[2:] or ['cpu']:check(d)
    else:run(sys.argv[1],*map(Path,sys.argv[2:]))
