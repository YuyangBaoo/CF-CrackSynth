"""Separate released-checkpoint analysis. This is a segmentor, not a generator.
All architecture and input choices fixed using the CSF release and CSF validation alone.
Commands: PYTHONPATH=core python reference_umit.py parts U-MiT_best_val.pth out {calibrate,score}
"""
from pathlib import Path
import sys,time,hashlib,json,io
import numpy as np,torch
import material as m, anchors, fastscore as fs,scorelab as ev,reviewload,fastregion as fr
import segmentation_models_pytorch as smp
from protocol_checks import fingerprint
EXPECTED='8be0ec64b6aa405a01e2fca5611c7f7e125af081767d50ef30b7e1af7d990c79'
NORMS=['unit','imagenet','signed']
def read_model(f):
    assert fingerprint(f)==EXPECTED
    weights=torch.load(f,map_location='cpu',weights_only=True)
    assert len(weights)==894 and all(k.startswith('unet.') for k in weights)
    net=smp.Unet('mit_b4',encoder_weights=None,in_channels=3,classes=1)
    net.load_state_dict({k.removeprefix('unet.'):v for k,v in weights.items()},strict=True)
    return net.eval().cuda()
@torch.inference_mode()
def predict(model,x,norm):
    res=[]
    for i in range(0,len(x),8):
        a=m.image_tensor(x[i:i+8],'cuda')
        if norm=='imagenet':
            a=(a-a.new_tensor([.485,.456,.406])[None,:,None,None])/a.new_tensor([.229,.224,.225])[None,:,None,None]
        elif norm=='signed':a=2*a-1
        elif norm!='unit':raise ValueError(norm)
        res.append(model(a).sigmoid()[:,0].cpu().numpy())
    return np.concatenate(res)
def volume(y,p,t):
    s=p>=t
    tp=int(np.count_nonzero(s&y));k=int(np.count_nonzero(s));g=int(np.count_nonzero(y))
    union=(s|y).sum((1,2));hit=(s&y).sum((1,2))
    return dict(threshold=t,tp=tp,pred=k,ref=g,miou_binary_global=tp/(k+g-tp),
                image_iou=float(np.mean(hit[union>0]/union[union>0])),
                image_dice=m.per_image_dice(y,p,t),dice_global=2*tp/(k+g))
def order(rows,role):
    a=sorted([r for r in rows if r['split']==role],key=lambda r:(m.sid('9187um|'+r['sample_id']),r['sample_id']))
    assert len(a)==len({r['sample_id'] for r in a})==5000
    return a
def new(p,d):
    with p.open('x') as f:json.dump(d,f,sort_keys=True,indent=1,allow_nan=False)
def calibration(z,model,base,rows):
    r=order(rows,'val')
    # Validation for both normalization and threshold, all 5000 cases. Never use CSF test for selection.
    x,y=m.arr(z,r,need_mask=True)
    print('read validation',x.shape,flush=True)
    details={}
    for nm in NORMS:
        p=predict(model,x,nm)
        details[nm]=dict(cal=fs.calibrate(y,p),half=volume(y,p,.5))
        print(nm,details[nm]['half'],flush=True)
        del p
    best=max(NORMS,key=lambda v:details[v]['half']['image_dice'])
    cut=details[best]['cal']['threshold']
    state=dict(weights=EXPECTED,script=fingerprint(__file__),version=smp.__version__,
               n_parameters=sum(v.numel() for v in model.parameters()),size=256,activation='sigmoid',
               choice='maximize validation image Dice at .5, tie order unit/imagenet/signed. Within chosen method take smallest maximizing validation threshold',
               normalization=best,threshold=cut,validation=details,n_val=len(r),ids=m.sid('\n'.join(a['sample_id'] for a in r)))
    new(base/'calibration.json',state)
    print('chosen',best,cut,fingerprint(base/'calibration.json'),flush=True)
def assess(z,model,base,rows):
    state=json.loads((base/'calibration.json').read_text())
    assert state['weights']==EXPECTED and state['script']==fingerprint(__file__)
    nm=state['normalization'];cut=state['threshold']
    if not (base/'csf_check.json').is_file():
        r=order(rows,'test')
        x,y=m.arr(z,r,need_mask=True)
        p=predict(model,x,nm)
        stats=dict(half=volume(y,p,.5),selected=volume(y,p,cut),n=len(x),ids=m.sid('\n'.join(a['sample_id'] for a in r)))
        new(base/'csf_check.json',stats)
        print('csf test',stats,flush=True)
        del x,y,p
    for j,t in enumerate(m.D):
        file=base/(t+'.json')
        if file.is_file():continue
        d=ev.items(z,t,'test')
        p=predict(model,d['rgb'],nm);y=d['y']
        score,boot=fs.metrics(y,p,parents=d['parents'],draws=2000,seed=9187+j)
        a=np.array([[np.nan if k is None else k for k in fr.structure(p0>=cut,g)[3:]] for p0,g in zip(p,y,strict=True)])
        st={s:float(v) for s,v in zip(['dice','cldice','bf1'],np.nanmean(a,axis=0),strict=True)}
        st['regions']=fr.region(d['ref'],p)
        info=dict(arm='UMiT',n=len(y),cal=state,score=score,operating=fs.deploy(y,p,cut),half=fs.deploy(y,p,.5),structure=st,
                  review=reviewload.assess(reviewload.scores_batch(p),d['cards']))
        np.save(file.with_suffix('.boot.npy'),boot,allow_pickle=False)
        new(file,info);print('report',t,flush=True)
        del p,d,y
if __name__=='__main__':
    part,file,base,action=sys.argv[1:]
    base=Path(base);base.mkdir(parents=True,exist_ok=True)
    anchors.setup(0)
    net=read_model(file)
    f,z=m.open_archive(part)
    with f,z:
        rows=m.records(z,'csf50k_full')
        if action=='calibrate':calibration(z,net,base,rows)
        elif action=='score':assess(z,net,base,rows)
        else:raise ValueError('calibrate or score')
