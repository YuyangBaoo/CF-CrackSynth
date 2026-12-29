"""Fixed probe test on retained validation, never on benchmark test."""
import numpy as np,json,torch,time
from pathlib import Path
import anchors,matrix,material as m,scenes,observer as ob,fastscore as fs,startup,ruler
from protocol_checks import fingerprint
D=m.D
def pilot(source,target,net,train,plain,sv,tv,weights,out):
    sid,(x,y)=train
    tid,tx=plain
    sov,(vx,vy)=sv
    tov,(ax,ay)=tv
    assert not (set(sid)&set(sov) or set(tid)&set(tov))
    tick=time.monotonic()
    b=ob.make_bank(tx,tid,y,sid)
    obs=ob.estimate(net,b,y)
    elapsed=time.monotonic()-tick
    keys=list(ob.CONTROLS)
    cal={}
    for part,xx,yy in [('source_cal',vx,vy),('assessment',ax,ay)]:
        scores=ob.apply(net,xx,obs,keys)
        scores['anchor']=m.predict(net,xx,batch=8)
        if part=='source_cal':
            cal={k:fs.calibrate(yy,p) for k,p in scores.items()}
        else:
            results={}
            for k,p in scores.items():
                md=fs.metrics(yy,p)
                results[k]=dict(**md,operating=fs.deploy(yy,p,cal[k]['threshold']))
        del scores
    result=dict(source=source,target=target,seed=0,role='retained_validation',weights=weights,
                exposure=ob.metadata(b[0]),calibration=cal,observer=obs,results=results,seconds_fit=elapsed)
    path=Path(out)/f'{source}_to_{target}.json'
    with path.open('x') as f:json.dump(result,f,indent=1,allow_nan=False)
    return result
def run(z,models,out,progress=None,order=(0,3,2,4,1)):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    src={};rgb={};vals={}
    for i in order:
        source=D[i]
        ck,info=startup.load(Path(models)/source/'0')
        anchors.setup(0)
        net=ruler.prepnet(ck)
        src[i]=matrix.samples(z,source,labeled=True)
        assert info['fit_digest']==scenes.ids_digest(src[i][0])
        if i not in vals:vals[i]=matrix.samples(z,source,'val',labeled=True)
        for t,target in enumerate(D):
            if i==t:continue
            result=out/f'{source}_to_{target}.json'
            if result.exists():
                old=json.loads(result.read_text())
                assert old['weights']==info['sha256'] and old['role']=='retained_validation'
                continue
            if progress is not None:progress.update(task='probe_validation',source=i,target=t)
            print('start',source,target,flush=True)
            if t not in rgb:rgb[t]=matrix.samples(z,target)
            if t not in vals:vals[t]=matrix.samples(z,target,'val',labeled=True)
            pilot(source,target,net,src[i],rgb[t],vals[i],vals[t],info['sha256'],out)
        del net,ck
        torch.cuda.empty_cache()
    return 'done'
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('parts');p.add_argument('anchors');p.add_argument('out')
    p.add_argument('--order',type=int,nargs='+',default=[0,3,2,4,1])
    args=p.parse_args();raw,z=m.open_archive(args.parts)
    with raw,z:run(z,args.anchors,args.out,order=args.order)
