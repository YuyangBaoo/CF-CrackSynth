"""Re-score locked models at one another's source cutoffs on the 256 grid.

This descriptive diagnostic runs after test access. It never changes training,
scores, calibration, test membership, the primary endpoint or conclusions.
"""
from pathlib import Path
import sys,os,time,hashlib,itertools,json
import numpy as np
ROOT=Path(sys.argv[1]).resolve()
HERE=Path(__file__).resolve().parent
OUT=HERE/'grid'
for f in (ROOT,ROOT/'core'):
    if f.is_dir():sys.path.insert(0,str(f))
import anchors,torch,material as m,trainlab as tl,scorelab as sl,ruler,fastscore as fs
def digest(f):
    with Path(f).open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
ARMS=('anchor','H','v6_unlinked','v6')
def run(mode,archive):
    pilot=mode=='pilot'
    assert pilot or mode=='run'
    plan=dict(posthoc=True,code=digest(__file__),series=['A','B','D'],arms=list(ARMS),grid=256,
       policy='Cross the four fixed source thresholds on identical scores, retaining 0.5 as an additional fixed cutoff. Retain per-image TP, FP, positive and negative counts only. Reproduce the integer totals at the original operating point for every fitted model.',
       interpretation='Half the sum of the score changes at fixed cutoffs plus half the sum of the cutoff changes at fixed scores equals the total change. Descriptive arithmetic for fitted models. The score component still includes calibration differences.')
    if pilot:tl.dump(OUT/'plan.json',plan)
    key=digest(OUT/'plan.json')
    assert tl.read(OUT/'plan.json')==plan
    if not pilot:
        sample=tl.read(OUT/'pilot.json')
        assert sample['plan']==key and len(sample['files'])==1
        assert all(digest(OUT/f)==h for f,h in sample['files'].items())
    t0=time.monotonic()
    raw,z=m.open_archive(archive)
    verify={}
    targets=m.D[1:2] if pilot else list(m.D)+['deepcrack']
    with raw,z:
        for t in targets:
            deep=t=='deepcrack'
            src=ROOT/'deep' if deep else ROOT
            runs=src/'results'if deep else src/'retrospective_scores'
            if deep:
                with np.load(src/'test_grid.npz',allow_pickle=False)as f:
                    xx,yy=f['rgb'],f['masks']
                assert len(yy)==236
            else:
                images=sl.items(z,t,'test')
                xx,yy=images['rgb'],images['y']
                del images
            assert xx.shape==(len(yy),256,256,3) and yy.shape==(len(xx),256,256)
            P=yy.sum((1,2),dtype=np.int64)
            N=256**2-P
            for b,s,i in itertools.product(['A']if pilot or deep else['A','B'],m.D[:1]if pilot else m.D,range(1)if pilot else range(3)):
                if s==t:continue
                seq=tl.route(runs,b,s,t)
                ref=[tl.read(seq/(a+'_'+str(i)+'.json'))for a in ARMS]
                assert all((a['source'],a['target'],a['seed'],a['branch'])==(s,t,i,b)for a in ref)
                out=tl.route(OUT,b,s,t)/(str(i)+'.npz')
                thresholds=[v['cal']['threshold']for v in ref]
                cuts=sorted(set(thresholds+[.5]))
                models=[v['model']for v in ref]
                if not out.exists():
                    assert pilot==(s==m.D[0] and t==m.D[1] and b=='A' and i==0)
                    items=[]
                    for r,cut in zip(ref,thresholds,strict=True):
                        anchors.setup(i)
                        weights=tl.get_state(src/'models',r['model'])
                        net=ruler.prepnet(weights)
                        p=m.predict(net,xx,batch=8)
                        del net,weights
                        assert np.isfinite(p).all()and p.shape==yy.shape
                        deploy=fs.deploy(yy,p,cut)
                        assert all(deploy[k]==r['operating'][k] for k in ('tp','fp','fn','threshold','n','predicted'))
                        bins=[]
                        for u in cuts:
                            positive=p>=u
                            tp=(positive&yy).sum((1,2),dtype=np.int64)
                            fp=positive.sum((1,2),dtype=np.int64)-tp
                            bins.append(np.stack((tp,fp),axis=-1))
                        items.append(bins)
                        del p,positive
                    out.parent.mkdir(parents=True,exist_ok=True)
                    tmp=out.with_suffix('.writing.npz')
                    np.savez_compressed(tmp,plan=key,arms=ARMS,model=models,primary=thresholds,thresholds=cuts,
                         counts=np.array(items,dtype=np.uint32),npos=P,nneg=N)
                    tmp.replace(out)
                with np.load(out,allow_pickle=False)as rec:
                    assert rec['plan'].item()==key and rec['model'].tolist()==models
                    assert rec['arms'].tolist()==list(ARMS)and rec['primary'].tolist()==thresholds and rec['thresholds'].tolist()==cuts
                    assert np.array_equal(rec['npos'],P)and np.array_equal(rec['nneg'],N)
                    a=rec['counts'].astype(np.int64)
                    assert a.shape==(4,len(cuts),len(yy),2)and (np.diff(a,axis=1)<=0).all()
                    for j,(entry,cut)in enumerate(zip(ref,thresholds,strict=True)):
                        assert a[j,cuts.index(cut)].sum(0).tolist()==[entry['operating'][k] for k in ('tp','fp')]
                verify[out.relative_to(OUT).as_posix()]=digest(out)
                print('verified',len(verify),b,s,t,i,round(time.monotonic()-t0,2),flush=True)
            del xx,yy
            torch.cuda.empty_cache()
    assert len(verify)==(1 if pilot else 135)
    tl.dump(OUT/(mode+'.json'),dict(plan=key,files=verify))
if __name__=='__main__':
    assert __debug__
    run(sys.argv[2],Path(sys.argv[3]))
