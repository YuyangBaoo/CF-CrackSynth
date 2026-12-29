"""Score role permutations from the sealed training run. Historical only."""
import sys,time,itertools,json
from pathlib import Path
from role_fit import ROLES,ARMS,sha
def work(pilot,raw,original,out):
    import anchors,material as m,trainlab as tl,scorelab as sl,ruler,fastscore as fs
    name='pilot' if pilot else 'fit'
    seal=out/(name+'_sealed.json')
    saved=tl.read(seal)
    fitcode=sha(Path(__file__).with_name('role_fit.py'))
    assert saved['settings']['fit_code']==fitcode
    assert len(saved['files'])==(5 if pilot else 500)
    for k,h in saved['files'].items():assert sha(out/k)==h
    t0=time.monotonic()
    part,z=m.open_archive(raw);test={};cal={};files={}
    with part,z:
        for k in sorted(saved['files']):
            f=out/k;meta=tl.read(f)
            s,t,role,a=[meta[key] for key in ('source','target','role','arm')]
            assert s!=t and s in m.D and t in m.D and a in ARMS
            j,l,i=map(int,role)
            assert role in ROLES
            dest=out/(name+'_scores')/(s+'_to_'+t)/role
            report=dest/(a+'.json')
            if not (dest/'screening.json').exists():sl.training_audit(z,t,f.parent,dest/'screening.json')
            if not report.exists():
                if t not in test:test[t]=sl.items(z,t,'test')
                if s not in cal:cal[s]=sl.calibration(z,s)
                data=test[t];y=data['y']
                anchors.setup(i)
                net=ruler.prepnet(tl.get_state(out,meta['model']))
                c=sl.cal_all(net,None,[a],cal[s])[a]
                scores=m.predict(net,data['rgb'],batch=8)
                curve=fs.metrics(y,scores)
                op=fs.deploy(y,scores,c['threshold'])
                rec=dict(model=meta['model'],source=s,target=t,role=role,arm=a,cal=c,score=curve,
                        operating=op,fit=sha(f),failure=meta['failure'])
                tl.dump(report,rec)
                del net,scores
            rec=tl.read(report)
            assert rec['fit']==sha(f) and rec['model']==meta['model']
            if pilot:
                other=tl.read(tl.route(original,'A',s,t)/(a+'_'+str(i)+'.json'))
                assert all(rec[key]==other[key] for key in ['model','source','target','arm','cal','score','operating','failure']),a
                v=tl.read(dest/'screening.json')
                assert set(v)=={'rank'} and v['rank']==tl.read(tl.route(original,'A',s,t)/'screening.json')['rank']
            files[report.relative_to(out).as_posix()]=sha(report)
            if len(files)%25==0 or pilot:print('verified',len(files),s,t,role,a,round(time.monotonic()-t0,1),flush=True)
    tl.dump(out/(name+'_verified.json'),dict(arms=ARMS,role='012' if pilot else ROLES[1:],fit_code=fitcode,
                score_code=sha(Path(__file__)),seal=sha(seal),files=files))
if __name__=='__main__':
    if not __debug__ or sys.argv[1] not in ('pilot','run'):raise ValueError('choose pilot or run')
    work(sys.argv[1]=='pilot',*map(Path,sys.argv[2:]))
