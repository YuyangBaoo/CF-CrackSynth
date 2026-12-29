"""Hardware accounting on deterministic shape-matched inputs. No archive or test data.
Run on an otherwise idle accelerator. Timer includes host launches and CUDA synchronization,
excludes file decoding, data movement, fitting, model loading and metric computation.
"""
from pathlib import Path
import os,sys,time,subprocess,json,csv
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent/'core'))
import anchors,material as m,trainlab as tl,scorelab as sl,observer as ob,ridge
from protocol_checks import fingerprint
def other_jobs():
    s=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).decode()
    return [i for i in s.splitlines() if i.strip() and i.strip()!=str(os.getpid())]
def one_band(x,index,w,b):
    k=2**index
    y=x.mean(1,True)
    if k>1:y=F.avg_pool2d(y,k)
    raw=ridge.strips(y)[0]
    if k>1:raw=F.interpolate(raw,(256,256),mode='bilinear',align_corners=False)
    return (raw[:,0]*w+b).sigmoid()
@torch.inference_mode()
def run(models,out):
    if other_jobs():raise RuntimeError('Other GPU jobs present. Rerun with an idle accelerator.')
    data=[];others=0
    for no,s in enumerate(m.D):
        t=m.D[(no+1)%len(m.D)]
        folder=tl.route(models,'A',s,t)
        ready=tl.read(folder/'complete.json')
        for seed in [0,1,2]:
            anchors.setup(seed)
            net,md=sl.get_net(models,folder,ready,'probe',seed)
            net.eval().requires_grad_(False)
            e=md['estimate']
            params=sum(p.numel() for p in net.parameters())
            weights=ob.coeff(e,['probe'])
            spec=e['heads']['ridge'];scale=e['index']
            if spec['fallback']:raise ValueError('ridge control fell back')
            assert spec['w']==np.eye(13)[0].tolist() and spec['t']==scale
            w=torch.tensor(1./spec['sd'],dtype=torch.float32,device='cuda')
            b=torch.tensor(-spec['center']/spec['sd'],dtype=torch.float32,device='cuda')
            for batch in [1,8]:
                x=torch.rand((batch,3,256,256),device='cuda',dtype=torch.float32)
                methods={'anchor':lambda:net(x).sigmoid()[:,0],
                         'probe':lambda:ob.pred_batch(net,x,weights)['probe'],
                         'ridge':lambda:one_band(x,scale,w,b)}
                y=ob.pred_batch(net,x,ob.coeff(e,['ridge']))['ridge']
                err=float((methods['ridge']()-y).abs().max())
                assert err<1.e-5,err
                del y
                for _ in range(6):
                    for f in methods.values():f()
                torch.cuda.synchronize()
                keys=list(methods);order=np.random.default_rng(9187+seed+100*batch)
                trial={k:[] for k in keys};peaks={k:[] for k in keys}
                for it in range(24):
                    for key in order.permutation(keys):
                        fn=methods[key]
                        torch.cuda.reset_peak_memory_stats()
                        resident=torch.cuda.memory_allocated()
                        torch.cuda.synchronize()
                        tick=time.perf_counter_ns()
                        z=fn()
                        torch.cuda.synchronize()
                        trial[key].append((time.perf_counter_ns()-tick)/1.e6/batch)
                        peaks[key].append(int(torch.cuda.max_memory_allocated()-resident))
                        del z
                for key in keys:
                    samples=trial[key]
                    data.append(dict(source=s,target=t,seed=seed,method=key,scale=scale,batch=batch,
                            weights=0 if key=='ridge' else params,median_ms=float(np.median(samples)),
                            q25_ms=float(np.quantile(samples,.25)),q75_ms=float(np.quantile(samples,.75)),
                            workspace_bytes=int(max(peaks[key])),ridge_error=err,raw_ms=samples))
                del x
            del net,weights
            others+=len(other_jobs())
        print('timed',s,t,flush=True)
    if others:raise RuntimeError('Concurrent accelerator jobs detected. Discard these times.')
    assert len(data)==90
    tl.dump(out,dict(workload='Device-resident 256 × 256 procedural RGB, 6 warmup and 24 measured calls in randomized order. Milliseconds per item, per-network medians. Peak allocation above resident input, weights and constants. The ridge arm restricts the computation to one selected band and is checked against the full score graph.',
                    device=torch.cuda.get_device_name(0),torch=str(torch.__version__),cuda=str(torch.version.cuda),
                    cudnn=torch.backends.cudnn.version(),script=fingerprint(__file__),results=data))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
