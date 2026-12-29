"""Only the original frozen scores. No reference counts passed to scoring.
Entries are keyed by SHA-256 of the plan and the model and input manifests."""
from field_plan import *
from concurrent.futures import ThreadPoolExecutor
import time
import reviewload as rl
def collapse(h,w,p):
    from external_eval import restore
    x=restore((h,w),p)
    assert np.isfinite(x).all() and x.min()>=0 and x.max()<=1
    z=rl.cell_scores(x).ravel()
    assert z.shape==(256,) and z.min()>=0 and z.max()<=1
    return z
def score_unit(base,rows,out,model,mode,worker,session):
    import trainlab as tl,observer as ob,external_eval as ev,ruler,anchors
    weights=None
    if mode=='probe':
        spec=rd(base/'models'/model['record'])
        weights=ob.coeff(spec['estimate'],list(ob.EXTERNAL))
        group=list(ob.EXTERNAL)
    else:group=[mode]
    anchors.setup(model['seed'])
    net=ruler.prepnet(tl.get_state(base/'models',model['model']))
    score=[];pending=[]
    for i,h,w in rows:
        x=np.load(base/'field_tiles'/('%06d.npy'%i),allow_pickle=False)
        v=ev.predict_tiles(net,x,group,weights)[mode]
        pending.append(worker.submit(collapse,h,w,v))
        if len(pending)>=8:score.append(pending.pop(0).result())
    for q in pending:score.append(q.result())
    assert len(score)==len(rows)
    temp=out.with_suffix('.work.npz')
    np.savez_compressed(temp,scores=np.stack(score),sequence=np.array([k[0] for k in rows]),model=model['model'],
            record=model['record_hash'],session=session)
    temp.replace(out)
    del net
def payload(base,ready):
    rows=[]
    for r in ready['shards']:
        f=base/'field/cache'/('%02d.json'%r['rank'])
        assert r['cache']==sha(f)
        seq=rd(f)['entries']
        for a in seq:
            if a['exclude']:continue
            file=base/'field_tiles'/('%06d.npy'%a['index'])
            assert sha(file)==a['tiles']
            assert np.load(file,allow_pickle=False,mmap_mode='r').shape==(a['nwin'],256,256,3)
            rows.append((a['index'],a['height'],a['width']))
    assert [u[0] for u in rows]==ready['keep']
    return rows
def run(base,jobs=5):
    check(base)
    folder=base/'field';out=folder/'scores'
    out.mkdir(parents=True,exist_ok=True)
    assert not (folder/'complete.json').exists()
    ready=rd(folder/'ready.json')
    lock=sl.validate(base/'freeze.json',base/'models')
    assert ready['plan']==sha(folder/'plan.json') and ready['identity']==sha(folder/'identity.json')
    rows=payload(base,ready)
    session=sha(folder/'ready.json')
    h=folder/'start_scores.json'
    if not h.exists():dump(h,dict(utc=now(),ready=session))
    assert rd(h)['ready']==session
    files={};start=time.monotonic()
    with ThreadPoolExecutor(jobs) as worker:
        for source,seed,mode in itertools.product(sl.D,range(3),MODES):
            key=source+'_'+str(seed)+'_'+mode+'.npz';f=out/key
            item=lock['models'][f'A/{source}_to_cif/{mode}/{seed}']
            assert item['arm']==mode and item['source']==source and item['seed']==seed
            if not f.exists():score_unit(base,rows,f,item,mode,worker,session)
            with np.load(f,allow_pickle=False) as data:
                assert data['session'].item()==session and data['model'].item()==item['model']
                assert data['record'].item()==item['record_hash'] and data['sequence'].tolist()==ready['keep']
                assert data['scores'].shape==(len(rows),256) and np.isfinite(data['scores']).all()
            files[key]=sha(f)
            print(len(files),key,'s',round(time.monotonic()-start,1),flush=True)
    assert len(files)==90
    dump(folder/'complete.json',dict(utc=now(),files=files,ready=session,start=sha(h),plan=ready['plan']))
def test(base):
    """Smoke test against an artificial grid, without test images or stored labels."""
    import external_cache as ec,external_eval as ev,observer as ob,ruler,trainlab as tl,anchors,material as m
    lock=sl.validate(base/'freeze.json')
    anchors.setup(0)
    mode='probe';s='cracktree260'
    rec=lock['models'][f'A/{s}_to_cif/{mode}/0']
    assert sha(base/'models'/rec['record'])==rec['record_hash']
    md=rd(base/'models'/rec['record']);net=ruler.prepnet(tl.get_state(base/'models',rec['model']))
    weight=ob.coeff(md['estimate'],list(ob.EXTERNAL))
    for h,w in [(549,861),(1403,1777)]:
        rgb=np.random.default_rng(h).integers(0,256,(h,w,3),dtype=np.uint8)
        x=ec.make_tiles(rgb)
        for k in ['anchor','probe']:
            if k=='anchor':
                p=ev.predict_tiles(net,x,['anchor'],None)[k]
                ref=cf.reconstruct(rgb,lambda b:m.predict(net,b,batch=8))
            else:
                p=ev.predict_tiles(net,x,list(ob.EXTERNAL),weight)[k]
                ref=cf.reconstruct(rgb,lambda b:ob.apply(net,b,md['estimate'],list(ob.EXTERNAL))[k])
            assert np.array_equal(collapse(h,w,p),rl.cell_scores(ref).ravel())
        print('same native grid',h,w,flush=True)
if __name__=='__main__':
    if not __debug__:raise ValueError('assertions required')
    if sys.argv[1]=='test':test(Path(sys.argv[2]))
    elif sys.argv[1]=='run':run(Path(sys.argv[2]),*map(int,sys.argv[3:]))
    else:raise ValueError('test or run')
