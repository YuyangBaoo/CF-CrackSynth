"""Retrospective reconstruction of each complete component queue, with score ties intact.
Calls frozen scoring code. Acceptance requires equality at all six prior allowances.
Pixel scores, RGB and component coordinates are not exported. No fitting or field data.
"""
from pathlib import Path
import json,sys,hashlib,os,time,concurrent.futures as cf,multiprocessing as mp,itertools
import numpy as np
ARMS=('anchor','H','H_edge','v6_unlinked','v6','st')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def validate(fp,tp,n,g,summary):
    assert fp.dtype.kind==tp.dtype.kind=='i'
    assert fp.ndim==tp.ndim==1 and fp.size==tp.size
    assert fp[0]==tp[0]==0 and n>0 and g>0
    assert np.all(np.diff(fp)>=0) and np.all(np.diff(tp)>=0) and tp[-1]<=g
    assert np.all(np.diff(fp+tp)>0)
    assert [v['allowance'] for v in summary]==list(range(1,7))
    for b,r in enumerate(summary,1):
        last=np.searchsorted(fp,b*n,side='right')-1
        win=np.searchsorted(tp,tp[last],side='left')
        assert r['covered']==bool(fp[-1]>=b*n)
        assert r['recall']==int(tp[win])/g and r['achieved_fppi']==int(fp[win])/n
        assert r['proposals_per_image']==int(tp[win]+fp[win])/n
def build(pfile,yfile,prior,dest,model):
    import torch
    from fastregion import candidate
    from metrics_ref import ranked_froc
    torch.set_num_threads(1)
    yy=np.load(yfile,allow_pickle=False,mmap_mode='r')
    pp=np.load(pfile,allow_pickle=False,mmap_mode='r')
    n=len(yy);assert n==len(pp)
    gt=read(prior)
    assert gt['model']==model and gt['role']=='test'
    reg=gt['structure']['regions'];raw=[]
    for i in range(0,n,8):
        x=np.asarray(pp[i:i+8]).copy()
        scores=torch.nn.functional.interpolate(torch.from_numpy(x)[:,None],size=(512,512),mode='bilinear',align_corners=False)[:,0].numpy()
        raw.extend(candidate(g,s) for g,s in zip(yy[i:i+8],scores,strict=True))
    res=ranked_froc(raw);g=res['n_gt']
    assert g==reg['gt_components'] and res['summary']==reg['fixed_queue']
    curve=np.asarray(res['curve'])
    fp=np.rint(curve[:,0]*n).astype('int32');tp=np.rint(curve[:,1]*g).astype('int32')
    validate(fp,tp,n,g,reg['fixed_queue'])
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,fp=fp,tp=tp,n=n,g=g,model=model,prior=sha(prior))
    tmp.replace(dest)
    del yy,pp
    pfile.unlink()
    return str(dest)
def run(mode,archive,base,ncpu):
    import anchors,material as m,scorelab as sl,ruler,trainlab as tl
    assert mode in ['pilot','run'] and ncpu in range(1,13)
    root=base/'queues'
    scratch=base/'queue_tmp';scratch.mkdir(parents=True,exist_ok=True)
    seal=root/'pilot.json';script=sha(Path(__file__))
    if mode=='run':assert read(seal)['script']==script
    part,z=m.open_archive(archive)
    t0=time.perf_counter();done={};pending=set()
    def save(dest):
        dest=Path(dest);done[dest.relative_to(root).as_posix()]=sha(dest)
        if len(done)%24==0 or mode=='pilot':print('queue verified',len(done),round(time.perf_counter()-t0,1),flush=True)
    def collect(all_jobs=False):
        if not pending:return
        for job in cf.wait(pending,return_when=cf.ALL_COMPLETED if all_jobs else cf.FIRST_COMPLETED).done:
            save(job.result());pending.remove(job)
    with part,z,cf.ProcessPoolExecutor(ncpu,mp_context=mp.get_context('spawn')) as pool:
        for t in m.D:
            if mode=='pilot' and t!=m.D[1]:continue
            d=sl.items(z,t,'test')
            yf=scratch/(t+'.npy')
            np.save(yf,d['ref'],allow_pickle=False)
            for s,i,b in itertools.product(m.D,range(3),('A','B')):
                if s==t or (mode=='pilot' and (s!=m.D[0] or i or b!='A')):continue
                anchors.setup(i)
                folder=tl.route(base/'models',b,s,t)
                route=tl.route(base/'retrospective_scores',b,s,t)
                for arm in ARMS:
                    prior=route/(arm+'_'+str(i)+'.json')
                    dest=tl.route(root,b,s,t)/(prior.stem+'.npz')
                    if dest.exists():
                        with np.load(dest,allow_pickle=False) as v:
                            assert str(v['prior'])==sha(prior) and str(v['model'])==read(prior)['model']
                            validate(v['fp'],v['tp'],int(v['n']),int(v['g']),read(prior)['structure']['regions']['fixed_queue'])
                        save(dest);continue
                    while len(pending)>=ncpu+2:collect()
                    meta=read(folder/arm/(str(i)+'.json'))
                    assert meta['model']==read(prior)['model'] and meta['arm']==arm
                    net=ruler.prepnet(tl.get_state(base/'models',meta['model']))
                    score=m.predict(net,d['rgb'],batch=8)
                    pf=scratch/(b+'_'+s+'_'+t+'_'+arm+'_'+str(i)+'.npy')
                    np.save(pf,score,allow_pickle=False)
                    del net,score
                    pending.add(pool.submit(build,pf,yf,prior,dest,meta['model']))
            collect(True);yf.unlink()
    assert len(done)==(6 if mode=='pilot' else 720)
    tl.dump(root/(mode+'.json'),dict(script=script,files=done,methods=ARMS))
    print('complete',len(done),round(time.perf_counter()-t0,1),flush=True)
if __name__=='__main__':
    if not __debug__:raise ValueError('enable assertions')
    run(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]),int(sys.argv[4]))
