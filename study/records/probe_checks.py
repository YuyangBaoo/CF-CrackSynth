"""Label-free mechanistic audit outside the predictive protocol.
No outcome (target-test or target-training annotation) enters this script.
Run after fitting, before any evaluation feedback. Only descriptive quantities.
PYTHONPATH=core python probe_checks.py parts models cif_rgb checks/
"""
import sys,numpy as np,torch,collections
from pathlib import Path
import material as m, matrix, ruler as ru, ridge,observer as ob, anchors,trainlab as tl
from protocol_checks import fingerprint
def criterion(info):
    """Verify the KKT certificate of the unit-norm, nonnegative Hotelling solution."""
    q=np.array(info['empirical_covariance'])
    s=np.maximum(np.array(info['zscore_std']),1e-5)
    Q=q/s[:,None]/s[None,:]+.1*np.eye(13)
    d=np.array(info['effect'])/s
    w=np.array(info['heads']['probe']['w'])*s
    if info['heads']['probe']['fallback']:
        return dict(fallback=True)
    unit=w@Q@w
    strength=float(w@d)
    g=Q@w*strength-d
    cert=max(abs(unit-1),max(0,-g.min()),np.abs(g*w).max(),-w.min(),max(0,-strength))
    if not cert<1e-5:raise AssertionError('KKT or unit-norm violation '+str(cert))
    per_signal=w*d
    return dict(fallback=False,certificate_error=float(cert),strength=strength,
                effect_photo=float(per_signal[:9].sum()),effect_net=float(per_signal[9:].sum()),
                nonzero_features=int((w>1e-7).sum()),net_active=bool(np.any(w[9:]>1e-7)),
                net_signal_share=float(per_signal[9:].sum()/strength),contributions=per_signal.tolist())
def transport(p,n,u,w):
    den=max(1e-10,float((u@w).std()))
    z=((p-n)@w)/den
    return dict(mean=float(z.mean()),fraction=float((z>0).mean()),pred_sd=den)
def validate_folds(arr,bk,info):
    a,b,u=arr
    # Allocate one scene per width-opacity combination in each fold, first appearance first.
    counter=collections.Counter()
    fold=[]
    for r in bk:
        key=r['width'],r['alpha']
        fold.append(counter[key]);counter[key]+=1
    assert len(counter)==16 and set(counter.values())=={4}
    which=np.asarray(fold)
    full=np.asarray(info['heads']['probe']['w'])
    q=ob.response(a,b,u,'probe')
    assert np.allclose(full,q,rtol=1e-6,atol=1e-6) or info['heads']['probe']['fallback']
    def group(f,train):
        select=which!=f if train else which==f
        return [w.reshape(64,-1,13)[select].reshape(-1,13) for w in (a,b,u)]
    reports=[]
    for i in range(4):
        tr=group(i,True);va=group(i,False)
        w=ob.response(*tr,'probe')
        fx=np.eye(13)[0]
        reports.append(dict(fold=i,probe=transport(*va,w),ridge=transport(*va,fx),fit=transport(*tr,w)))
    score=((a-b)@q).reshape(64,-1).mean(1)
    strength=[dict(width=float(k[0]),opacity=float(k[1]),n=counter[k],
                 value=float(np.mean([z for z,v in zip(score,bk) if (v['width'],v['alpha'])==k]))) for k in sorted(counter)]
    return dict(folds=reports,width_opacity=strength)
def energy(t,x,ids):
    idx=ru.perm(ids,'scene')[:64]
    records=[]
    for i in range(0,len(idx),8):
        v,b,_,_=ridge.signature(ru.tensors(x[idx[i:i+8]])).unbind(2)
        records.append((v.square()-b.square()).mean((2,3)).cpu().numpy())
    y=np.concatenate(records);first=y.mean(0)
    rng=np.random.default_rng(9187)
    data=y[rng.integers(0,len(y),size=(10000,len(y)))].mean(1)
    def choose(v):
        good=np.flatnonzero(v>0)
        return int(good[0]) if len(good) else int(v.argmax())
    count=np.bincount([choose(d) for d in data],minlength=5)
    return dict(target=t,index=choose(first),mean=first.tolist(),by_scene=y.tolist(),boot=count.tolist(),
                rate=float(count[choose(first)]/len(data)),no_positive=int((data.max(1)<=0).sum()))
def run(z,models,cif,output):
    output.mkdir(parents=True,exist_ok=True)
    for t in [*m.D,'cif']:
        path=output/(t+'-scale.json')
        ids,x=matrix.cache_cif(cif) if t=='cif' else matrix.samples(z,t)
        anchors.setup(0)
        e=energy(t,x,ids);tl.dump(path,e)
        for s in m.D:
            if s==t:continue
            folder=tl.route(models,'A',s,t);path=output/f'{s}_to_{t}.json'
            if path.exists():continue
            si,(_,sy)=matrix.samples(z,s,labeled=True)
            obs=ob.make_bank(x,ids,sy,si)
            items,sc,_=obs
            assert sc==e['index']
            assert ob.metadata(items)==tl.read(folder/'probe_bank.json')
            reports=[]
            for k in range(3):
                anchors.setup(k)
                md=tl.read(folder/'observer'/(str(k)+'.json'))
                info=md['estimate']
                assert info['index']==sc
                net=ru.prepnet(tl.get_state(models,md['model']))
                vals=ob.inputs(net,items,sc)
                reports.append(dict(seed=k,model=md['model'],certificate=criterion(info),**validate_folds(vals,items,info)))
                del net,vals
            tl.dump(path,dict(source=s,target=t,reports=reports,script=fingerprint(__file__)))
            print(s,'to',t,flush=True)
if __name__=='__main__':
    _,archive,models,cif,output=sys.argv
    x,z=m.open_archive(archive)
    with x,z:run(z,Path(models),Path(cif),Path(output))
