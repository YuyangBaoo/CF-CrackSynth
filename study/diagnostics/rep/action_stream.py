"""Bounded-memory version. Independently compares any earlier outputs available.
Post hoc diagnostics of frozen models on the original CiF panel.
Source thresholds are read from the existing fit records. No tuning or test-time fitting.
Requires the exact caches, reference masks and fitted models specified by the original record.
"""
import sys, json, time, hashlib, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
BASE=Path(sys.argv[1]).resolve(); HERE=Path(__file__).resolve().parent
if (BASE/'core').is_dir():sys.path.insert(0,str(BASE/'core'))
import anchors,trainlab as tl,ruler,external_eval as ev,reviewload as rl, panel_metrics as pm
ARMS=['H','v6_unlinked','v6']
OUT=HERE/'stream'
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def check_image(y,p,tt,primary,save):
    h,w=y.shape
    pred=ev.restore(y.shape,p)
    on=((y&7)>0)
    off=(y==0)
    tp=[]
    for t in tt:
        sel=pred>=t
        tp.append([int(np.count_nonzero(sel&on)),int(np.count_nonzero(sel&off))])
        if save and t==primary:
            np.savez_compressed(save,mask=np.packbits(sel,axis=1),code=y,scoretiles=p)
    return np.array(tp,'int64'),rl.cell_scores(pred),rl.bins(on)[0],rl.bins(y<8)[0]
def run(which,indices=None):
    import torch
    lock=read(BASE/'freeze.json')
    cache=BASE/'panelcache'
    ready=read(cache/'ready.json')
    assert sha(BASE/'freeze.json')==ready['lock']
    sel=ready['items']
    assert len(sel)==480
    ids=[k['meta']['uid'] for k in sel]
    assert len(set(ids))==480
    packs=OUT if indices is None else HERE/'tiles';packs.mkdir(exist_ok=True)
    plan=dict(arms=ARMS,source=tl.D,seed=[0,1,2],first=tl.D[0],calibration='Both thresholds for each comparison, plus 0.50. Cross unchanged decision rules. No tuning. The primary endpoint remains R1.',other='Retain the scores for all 256 cells. Five ordered opportunities per photograph. Test all three comparisons with pairwise image transitions.',purpose='post hoc diagnosis after inspecting aggregate results, source thresholds and selected photo counts',lock=ready['lock'],entry=sha(__file__))
    if which=='pilot':
        assert indices is None
        tl.dump(packs/'plan.json',plan)
    if indices is None:assert read(OUT/'plan.json')==plan
    if which=='run' and indices is None:
        pilot=read(OUT/'pilot.json')
        assert pilot['plan']==sha(OUT/'plan.json') and len(pilot['fits'])==3
        for k,h in pilot['fits'].items():assert sha(OUT/k)==h
    checked={};t0=time.monotonic()
    def data(i):
        a=sel[i];u=cache/('%05d'%a['i'])
        assert a['i']==i+1
        yfile=u/'ref.npz';tfile=u/'tiles.npy'
        assert sha(yfile)==a['reference'] and sha(tfile)==a['rgb_tiles']
        return yfile,tfile
    idx=list(range(480)) if indices is None else indices
    loaded=[data(i)for i in idx]
    print('verified inputs',len(idx),len(loaded),flush=True)
    def one(s,seed,a,info,tt,work):
        anchors.setup(seed)
        name=s+'_'+str(seed)+'_'+a
        src=BASE/'panelresults'/(name+'.json')
        rec=read(src);old=src.with_suffix('.stats.npz')
        assert sha(old)==rec['sha256']
        state=tl.get_state(BASE/'models',info['model'])
        assert anchors.state_hash(state)==rec['model']==info['model']
        threshold=info['cal']['threshold'];assert threshold==rec['threshold']
        net=ruler.prepnet(state)
        dest=packs/(name+'.npz')
        if indices is not None or not dest.is_file():
            closed=[];q=[]
            for i,(yfile,tfile) in zip(idx,loaded,strict=True):
                with np.load(yfile,allow_pickle=False) as d:y=d['code']
                tile=np.load(tfile,allow_pickle=False)
                p=ev.predict_tiles(net,tile,[a],None)[a]
                save=packs/(name+'_%03d.npz'%i) if indices is not None else None
                q.append(work.submit(check_image,y,p,tt,threshold,save))
                if len(q)>6:closed.append(q.pop(0).result())
            closed.extend(j.result() for j in q)
            counts,cells,truth,valid=[np.stack(x)for x in zip(*closed)]
            with np.load(old,allow_pickle=False)as test:
                expected=test['operating'][idx,:]
            a1=counts[:,tt.index(threshold),:]
            assert np.array_equal(a1,expected[:,:2]),(name,a1.sum(0),expected[:,:2].sum(0),abs(a1-expected[:,:2]).max())
            assert np.array_equal(truth.sum((1,2)),expected[:,2])
            assert np.array_equal(valid.sum((1,2)),expected[:,2]+expected[:,3])
            if indices is None:
                report=json.loads(json.dumps(rl.assess(cells,truth,valid)))
                assert report==rec['review'],name
                temp=dest.with_suffix('.new.npz')
                np.savez_compressed(temp,cells=cells,truth=truth,valid=valid,counts=counts,thresholds=tt,primary=threshold,model=info['model'],original=sha(old),ids=ids)
                temp.replace(dest)
            else:
                with np.load(OUT/(name+'.npz'),allow_pickle=False)as chk:
                    for k,x in [('counts',counts),('cells',cells),('truth',truth),('valid',valid)]:
                        assert np.array_equal(chk[k][idx],x),k
        if indices is None:
            with np.load(dest,allow_pickle=False)as d:
                assert d['ids'].tolist()==ids and d['model'].item()==rec['model'] and d['primary'].item()==threshold
                assert d['thresholds'].tolist()==tt and d['original'].item()==sha(old)
            prior=HERE/'action'/dest.name
            if prior.exists():
                with np.load(dest,allow_pickle=False)as d, np.load(prior,allow_pickle=False)as b:
                    assert set(d.files)==set(b.files) and all(np.array_equal(d[k],b[k])for k in d.files)
            checked[dest.name]=sha(dest)
        print('verified',name,tt,'elapsed',round(time.monotonic()-t0,1),flush=True)
        del net
    with ThreadPoolExecutor(max_workers=5)as pool:
        for s in (tl.D[:1]if which=='pilot' or indices is not None else tl.D):
            for seed in (range(1)if which=='pilot' or indices is not None else range(3)):
                info={a:lock['models'][f'A/{s}_to_cif/{a}/{seed}'] for a in ARMS}
                tt=sorted(set([.50]+[v['cal']['threshold']for v in info.values()]))
                for a in ARMS:one(s,seed,a,info[a],tt,pool)
                torch.cuda.empty_cache()
    if indices is None:
        assert len(checked)==(3 if which=='pilot' else 45)
        tl.dump(OUT/(which+'.json'),dict(fits=checked,plan=sha(OUT/'plan.json')))
    print('all checks passed',flush=True)
if __name__=='__main__':
    assert __debug__
    mode=sys.argv[2];assert mode in ('pilot','run','images')
    run(mode,sorted(set(map(int,sys.argv[3:])))if mode=='images' else None)
