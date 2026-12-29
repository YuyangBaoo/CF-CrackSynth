"""Which part of the two-view objective uses correspondence?
No external inputs. The independence control is exact conditional on a minibatch.
"""
from pathlib import Path
import sys,hashlib,itertools,json,time,os,tempfile,datetime
U='v6_unlinked'
V='v6'
ORIGINAL=(U,V)
NEW=('outside','lift','support','product','within','interaction')
ALL=ORIGINAL+NEW
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def independent(q,p,mask,hinge,within):
    """Expected sum/(valid count+eps) after a uniform permutation in each group.
    For each x, d(x-y)+/dx equals 1(y<x). The analogous strict derivative in y
    is -1(x>y). Both are zero at equality. For absolute distance count both
    orientations. The dot product with these coefficients also gives the exact
    value. No differentiable sort or quadratic array is needed.
    """
    import torch
    b=q.shape[0] if within else 1
    x=q.reshape(b,-1).double()
    if hinge:x=x+.2
    y=p.reshape(b,-1).double()
    ok=mask.reshape(b,-1)
    with torch.no_grad():
        count=ok.sum(1,keepdim=True,dtype=torch.int32)
        def counts(a,v):
            order=torch.sort(v.masked_fill(~ok,float('inf')),dim=1).values
            lower=torch.searchsorted(order,a.contiguous(),out_int32=True)
            higher=count-torch.searchsorted(order,a.contiguous(),right=True,out_int32=True)
            return lower,higher
        lx,hx=counts(x,y);ly,hy=counts(y,x)
        gx=lx if hinge else lx-hx
        gy=-hy if hinge else ly-hy
        inv=ok.double()/count.clamp(min=1)
    return (((gx*x+gy*y)*inv).sum()/(count.sum()+1.e-6)).to(q.dtype)

def same(q,p,mask,hinge):
    import torch
    loss=torch.relu(.2-p+q) if hinge else torch.abs(q-p)
    return (loss*mask).sum()/(mask.sum()+1.e-6)

def special(net,im,roi,arm):
    """Exactly the original U base. Only the indicated terms change."""
    import torch
    import torch.nn.functional as F
    import anchors
    assert arm in ALL
    v,c,a,h=[roi[k] for k in ('placement','core','support','edge')]
    def view(i):return im[:,i].permute(0,3,1,2).contiguous().float()/255.
    z=net(view(0))
    w=v.float()*(1.+h.float())
    zero=.08*(F.softplus(z)*w).sum()/w.sum().clamp_min(1)
    zp=net(view(1))
    pos=.20*anchors.seg(zp,c.float(),v|c)
    base=pos+zero
    if arm==U:return base
    q,p=z.sigmoid(),zp.sigmoid()
    out=v&~a
    keep=same(q,p,out,False)
    delta=same(q,p,c,True)
    if arm==V:return base+.03*(keep+delta)
    if arm=='outside':return base+.03*keep
    if arm=='lift':return base+.03*delta
    if arm=='support':return base+.03*(keep+same(q,p,a,True))
    within=arm=='within'
    null=independent(q,p,out,False,within)+independent(q,p,c,True,within)
    if arm=='interaction':return base+.03*(keep+delta-null)
    return base+.03*null

def losses_on_bank(state,bank):
    """Descriptive loss values on a fixed ordering in eight groups of eight.
    No model updates and no target annotations. Used for endpoint controls only.
    """
    import torch,anchors,material as m,intervention as it
    net=m.model()
    net.load_state_dict(state,strict=True)
    net.to('cuda').eval()
    assert len(bank)==64
    rows=[]
    with torch.no_grad():
        for j in range(0,64,8):
            im,roi=it.collate(bank[j:j+8],'cuda')
            def image(i):return im[:,i].permute(0,3,1,2).contiguous().float()/255.
            q,p=net(image(0)).sigmoid(),net(image(1)).sigmoid()
            v,c,a=[roi[k] for k in ('placement','core','support')]
            for tag,mask,hinge in [('outside',v&~a,False),('lift',c,True)]:
                row=dict(group=j//8,term=tag,n=int(mask.sum()))
                row.update(paired=float(same(q,p,mask,hinge)),within=float(independent(q,p,mask,hinge,True)),
                           product=float(independent(q,p,mask,hinge,False)))
                rows.append(row)
    return rows
def check(device):
    import torch
    torch.manual_seed(9187)
    largest=0.;ng=0
    # Doubles allow a strict check against literal pair enumeration.
    for k in range(8):
        q=torch.rand(4,1,3,4,dtype=torch.float64,device=device)
        p=torch.rand_like(q)
        valid=torch.rand_like(q)>.3
        if k==0:valid[:]=False
        if k==1:valid[:]=True
        if k==2:valid[0]=False
        if k==3:valid[:]=False;valid[0,0,0,0]=True
        if k==4:p=q.clone()
        if k==5:q.mul_(.8);p=q+.2
        if k>=6:q=(q*4).floor()/4.;p=(p*4).floor()/4.
        for hinge,within in itertools.product([True,False],repeat=2):
            left=q.clone().requires_grad_();right=p.clone().requires_grad_()
            b=4 if within else 1
            v=independent(left,right,valid,hinge,within)
            g=torch.autograd.grad(v,(left,right))
            loss=left.sum()*0.+right.sum()*0.
            for x,y,z in zip(left.reshape(b,-1),right.reshape(b,-1),valid.reshape(b,-1),strict=True):
                a=x[z];d=y[z]
                if not a.numel():continue
                term=torch.relu(a[:,None]+.2-d[None,:]) if hinge else (a[:,None]-d[None,:]).abs()
                loss=loss+term.sum()/len(a)
            loss=loss/(valid.sum()+1.e-6)
            e=torch.autograd.grad(loss,(left,right))
            diff=max(abs(float((v-loss).detach())),*(float((x-y).abs().max()) for x,y in zip(g,e)))
            assert diff<1.e-12,(k,hinge,within,diff)
            ng+=1;largest=max(diff,largest)
    print('verified',device,ng,'values and both gradients, maximum error',largest,flush=True)
    return {'device':device,'n':ng,'error':largest}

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

def evaluate(state,arm,seed,data,cal):
    import numpy as np,anchors,ruler,material as m,scorelab as sl,fastscore as fs,fastregion
    anchors.setup(seed)
    net=ruler.prepnet(state)
    c=sl.cal_all(net,None,[arm],cal)[arm]
    p=m.predict(net,data['rgb'],batch=8);y=data['y']
    score=fs.metrics(y,p)
    op=fs.deploy(y,p,c['threshold'])
    rows=[fastregion.structure(s>=c['threshold'],g) for s,g in zip(p,y,strict=True)]
    structure={}
    for j,k in enumerate(('dice','cldice','bf1'),3):
        vals=[a[j] for a in rows if a[j] is not None]
        structure[k]=float(np.mean(vals)) if vals else None
        structure['n_'+k]=len(vals)
    assert abs(structure['dice']-op['dice_macro'])<1.e-10
    # The saved JSON has string keys (notably the floating calibration grid).
    # Compare like serialization with like, without rounding any values.
    result=dict(cal=c,score=score,operating=op,structure=structure,n=len(y))
    return json.loads(json.dumps(result,allow_nan=False))

def plan():
    return dict(hypothesis='Retrospective decomposition of link losses after the original evaluation. No selection or external re-test.',
        controls=list(ORIGINAL),extra=list(NEW),branches=['A','B'],batch=8,
        permutation='For each minibatch use each domain separately. Product pools its pixels. Within permutes that domain in each image. All permutations include fixed points and are integrated, never drawn.',
        interaction='Paired minus pooled product. Both branches receive gradients. This arm has no unconditional regularizer beyond U.',
        lift='Core only. Support variant extends the same margin to core and halo. All retain unmodified V6 inserted-view target.',
        outcome='R1 supervised follow-ups average the three outcomes, then the twenty directions equally. Show AP and threshold statistics. No independent claims from these retrospective controls.',
        contrasts=['v6-product','v6-within','within-product','outside-v6_unlinked','lift-v6_unlinked','v6-support','interaction-v6_unlinked'],
        code=sha(__file__))
def run(mode,archive,anchor,base,dev,out,original):
    import numpy as np,anchors,material as m,matrix,trainlab as tl,scenes,scorelab as sl
    assert mode in ['pilot','run'];pilot=mode=='pilot'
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
                        # Only this record's six candidate tensors occupy temporary space.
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
