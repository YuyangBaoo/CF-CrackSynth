"""Internal versioned analysis freeze. It is not external registration.
No test class or RGB fields are read here. State checks, calibration and checksums
are deliberately separated from external evaluation.
"""
from pathlib import Path
import sys,json,hashlib,platform
from datetime import datetime,timezone
from protocol_checks import fingerprint
HERE=Path(__file__).resolve().parent
D=['cracktree260','crack500','crackls315','cfd','s2ds_crack']
def now():return datetime.now(timezone.utc).isoformat()
def inv():
    paths=[*HERE.glob('*.py'),*HERE.glob('*.json')]
    return {p.name:fingerprint(p) for p in sorted(paths)}
def cfg():return json.loads((HERE/'protocol3.json').read_text(encoding='utf8'))
def read(f):return json.loads(Path(f).read_text(encoding='utf8'))
def save(f,d):
    f=Path(f);f.parent.mkdir(parents=True,exist_ok=True)
    with f.open('x',encoding='utf8') as out:json.dump(d,out,indent=1,sort_keys=True,allow_nan=False)
def status():
    import importlib.metadata as im,torch
    pk=['torch','torchvision','segmentation-models-pytorch','numpy','scipy','scikit-image','opencv-python-headless','timm','duckdb','pycocotools','pillow']
    return dict(python=sys.version,platform=platform.platform(),versions={k:im.version(k) for k in pk},
                gpu=torch.cuda.get_device_name(0),cudnn=torch.backends.cudnn.version(),cuda=torch.version.cuda)
def historical(gate_path,dev,models):
    import trainlab as tl,matrix
    sel=matrix.readlock(dev)
    gate=read(gate_path);config=cfg();d=config['historical']
    assert sel['cap']==64 and sel['rho']==1
    assert gate['rule']==fingerprint(HERE/'eligibility.json') and len(gate['signatures'])==20
    assert tl.A==d['A'] and tl.B==d['B'] and list(tl.ob.CONTROLS)==d['analytic']
    assert list(tl.PANEL)+list(tl.ob.EXTERNAL)==config['cif']['panel_arms']
    save(models/'design_lock.json',dict(utc=now(),stage='retrospective_protocol',files=inv(),development=sel,
              environment=status(),gate=fingerprint(gate_path),feasibility=gate['pass'],protocol=config))
def order():
    return [f'A/{s}_to_cif/{a}/{k}' for s in D for k in range(3) for a in cfg()['cif']['panel_arms']]
def make(archive,models,dev,training,ref6,reftrain,out):
    import material as m,anchors,trainlab as tl, matrix, scorelab as ev, scenes
    if out.exists():raise FileExistsError(out)
    design=read(models/'design_lock.json')
    cal=matrix.readlock(dev)
    assert design['development']==cal
    assert design['files']['protocol3.json']==inv()['protocol3.json']
    ids,rgb=matrix.cache_cif(training)
    assert len(set(ids))==len(ids)
    supply=scenes.ids_digest(ids)
    del rgb
    data={};seen={};states={};initial=now()
    f,z=m.open_archive(archive)
    with f,z:
        for s in D:
            folder=tl.route(models,'A',s,'cif')
            ready=read(folder/'complete.json')
            assert ready['seeds']==[0,1,2] and ready['arms']==tl.PANEL and ready['analytic']==list(tl.ob.EXTERNAL)
            sv=ev.calibration(z,s)
            for k in range(3):
                anchors.setup(k)
                for keys in [[x] for x in ready['arms']]+[ready['analytic']]:
                    name=keys[0]
                    rec=folder/('observer' if name in ready['analytic'] else name)/(str(k)+'.json')
                    net,md=ev.get_net(models,folder,ready,name,k)
                    r=md['regime']
                    assert r['branch']=='A' and r['source']==s and r['target']=='cif' and md['seed']==k
                    assert r['selection']==cal and r['target_ids']==supply and not r['replay_csf']
                    sig=md['model']
                    if name=='anchor':seen[s,k]=sig
                    assert md.get('anchor',sig)==seen[s,k]
                    if sig not in states:states[sig]=fingerprint(models/'weights'/(sig+'.pt'))
                    results=ev.cal_all(net,md.get('estimate'),keys,sv)
                    for arm in keys:
                        code=f'A/{s}_to_cif/{arm}/{k}'
                        data[code]=dict(arm=arm,seed=k,source=s,model=sig,cal=results[arm],
                                      record=rec.relative_to(models).as_posix(),record_hash=fingerprint(rec),failure=md.get('failure'))
                    del net
                print('sealed',s,k,len(data),flush=True)
    assert set(data)==set(order())
    q=dict(stage='frozen_before_test_fetch',started_utc=initial,utc=now(),scripts=inv(),environment=status(),
           protocol=cfg(),models=data,checksums=states,selection=cal,train_ids=ids,rgb_hash=fingerprint(training/'rgb.json'),
           reference_history=fingerprint(ref6),reference_train=fingerprint(reftrain),prior=fingerprint(models/'design_lock.json'))
    save(out,q)
    print('lock',fingerprint(out),flush=True)
def validate(frozen,models=None):
    d=read(frozen)
    assert d['stage']=='frozen_before_test_fetch' and set(d['models'])==set(order())
    assert d['scripts']==inv() and d['protocol']==cfg()
    for rec in d['models'].values():
        assert rec['model'] in d['checksums']
        if models is not None:assert fingerprint(models/rec['record'])==rec['record_hash']
    if models is not None:
        assert fingerprint(models/'design_lock.json')==d['prior']
        for k,v in d['checksums'].items():assert fingerprint(models/'weights'/(k+'.pt'))==v
    return d
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['retrospective','external','check'])
    for k in ('archive','models','dev','training','ref6','reftrain','out','gate'):p.add_argument('--'+k,type=Path)
    a=p.parse_args()
    if a.action=='retrospective':historical(a.gate,a.dev,a.models)
    elif a.action=='external':make(a.archive,a.models,a.dev,a.training,a.ref6,a.reftrain,a.out)
    else:print(len(validate(a.out,a.models)['models']))
