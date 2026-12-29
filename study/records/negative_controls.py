"""Supplementary, post-development falsification study on the 66 S2DS test
images with no white crack pixels in the distributed annotations. A digital
line and shade are interference controls, not field samples of those phenomena.
No model fitting, image selection by output, or feedback to a primary decision.
"""
from pathlib import Path
import json,sys,hashlib,csv
import numpy as np
KINDS=('meander','line','shade')
DOSES=(.18,.42)
def draw(id):
    seed=int(hashlib.sha256(('CPENG9187/negative1/'+id).encode('utf8')).hexdigest()[:16],16)
    r=np.random.default_rng(seed)
    swap=bool(r.integers(2));h=int(r.integers(96,161))
    xs=np.arange(32,224)
    step=r.choice([-1,0,1],len(xs)-1,p=[.32,.36,.32])
    walk=np.r_[0,step.cumsum()]
    # Reflect at width 28 to keep every influence strictly inside the image.
    jag=h+28-np.abs((walk+28)%112-56)
    return swap,xs,jag,np.full(len(xs),h)
def planes(id):
    swap,xs,jag,flat=draw(id)
    info={}
    for kind,ys in zip(KINDS,[jag,flat,flat],strict=True):
        a=np.zeros((256,256),np.float32)
        delta=np.arange(256)[:,None]-ys
        if kind=='shade':
            # Soft half-plane, 8 px transition at the midline.
            t=np.clip(.5+(np.arange(256)-flat[0])/8.,0,1)
            a[:]=(t*t*(3-2*t))[:,None]
        else:
            a[:,xs]=np.maximum(0.,1.-abs(delta)/3.)
        pix=xs*256+ys if swap else ys*256+xs
        info[kind]=(a.T if swap else a,pix)
    assert np.array_equal(np.sort(info['meander'][0].ravel()),np.sort(info['line'][0].ravel()))
    assert all(len(np.unique(v[1]))==192 for v in info.values())
    return info
def synthesis(ids,x):
    maps=[planes(i) for i in ids]
    data={'base':x}
    pix={}
    for k in KINDS:
        masks=np.stack([d[k][0] for d in maps])
        pix[k]=np.stack([d[k][1] for d in maps])
        for dose in DOSES:
            data[k,dose]=np.rint(x.astype('float32')*(1-dose*masks[...,None])).astype('uint8')
    return data,pix
def rows(ids,base,other,points,cut,meta):
    out=[]
    for uid,s,r,ix in zip(ids,base,other,points,strict=True):
        native=np.sort(s.ravel())
        def ranks(x):
            a=x.ravel()[ix]
            return (np.searchsorted(native,a,'left')+np.searchsorted(native,a,'right'))/(2.*native.size)
        before=ranks(s);after=ranks(r)
        silent=s.ravel()[ix]<cut;flag=r.ravel()[ix]>=cut
        out.append(dict(**meta,uid=uid,cut=cut,rank_before=float(before.mean()),rank_after=float(after.mean()),
                   rank_lift=float((after-before).mean()),top01_after=float((after>=.99).mean()),
                   base_alert=float((~silent).mean()),alert_after=float(flag.mean()),
                   added_alert=float((silent&flag).mean()),removed_alert=float((~silent&~flag).mean())))
    return out
def selftest():
    ids=['test'+str(i) for i in range(8)]
    x=np.full((8,256,256,3),121,np.uint8)
    d,j=synthesis(ids,x)
    def f(y):return 1-y[:,:,:,0].astype('float32')/255.
    for k in KINDS:
        for a in DOSES:
            rr=rows(ids,f(x),f(d[k,a]),j[k],.65,{})
            assert all(u['rank_lift']==.5 and u['rank_after']==1. for u in rr)
            null=rows(ids,f(x),f(x),j[k],.65,{})
            assert all(u['rank_lift']==0 and u['rank_after']==.5 for u in null)
            assert np.all(np.take_along_axis(d[k,a][:,:,:,0].reshape(len(ids),-1),j[k],axis=1)==round(121*(1-a*(.5 if k=='shade' else 1))))
    print('matched masks, ties, sign and coordinates passed')
def run(core,archive,models,scores,out):
    sys.path.insert(0,str(core))
    import material as m,matrix,scorelab as ev,trainlab as tl,observer as ob,anchors
    f,z=m.open_archive(archive)
    out.mkdir(exist_ok=True,parents=True)
    t='s2ds_crack'
    with f,z:ids,(x,y)=matrix.samples(z,t,'test',labeled=True)
    absent=~y.any((1,2))
    assert len(ids)==93 and int(absent.sum())==66
    ids=[u for u,ok in zip(ids,absent) if ok]
    data,pix=synthesis(ids,x[absent])
    # Each source, all seeds, all 66 parents. Use saved source thresholds only.
    for s in m.D:
        if s==t:continue
        folder=tl.route(models,'A',s,t);main=tl.read(folder/'complete.json')
        dest=tl.route(scores,'A',s,t)
        assert tl.read(dest/'evaluated.json')['role']=='test'
        for seed in range(3):
            p=out/(s+'_'+str(seed)+'.csv')
            if p.exists():continue
            anchors.setup(seed);allrows=[]
            for group in [['anchor'],['H'],['v6_unlinked'],['v6'],['st'],['probe_H'],['probe','ridge','photo','angular','permuted']]:
                net,md=ev.get_net(models,folder,main,group[0],seed)
                cut={k:tl.read(dest/(k+'_'+str(seed)+'.json'))['cal']['threshold'] for k in group}
                def predict(arr):
                    if 'estimate' in md:return ob.apply(net,arr,md['estimate'],group)
                    return {group[0]:m.predict(net,arr,batch=8)}
                base=predict(data['base'])
                for typ in KINDS:
                    for a in DOSES:
                        pp=predict(data[typ,a])
                        for arm in group:
                            allrows+=rows(ids,base[arm],pp[arm],pix[typ],cut[arm],dict(source=s,seed=seed,arm=arm,kind=typ,dose=a))
                del net,base,pp
            assert len(allrows)==66*11*6
            tmp=p.with_suffix('.partial')
            with tmp.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
            tmp.replace(p);print('done',s,seed,flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:selftest()
    else:run(*map(Path,sys.argv[1:]))
