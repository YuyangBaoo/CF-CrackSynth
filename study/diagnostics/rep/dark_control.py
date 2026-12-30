"""A fixed, post hoc negative control. No training, selection or labels enter the score.
A single arithmetic transform is used on every 256-grid test input or test tile.
Keep the panel-specific resolution, ignored regions, tie rules and interpolation.
"""
import os,hashlib,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=Path(sys.argv[1]).resolve()
sys.path[:0]=[str(ROOT/'core'),str(ROOT)]
import material as m,scorelab as sl,trainlab as tl,panel_metrics as pm,external_eval as ev
OUT=HERE/'dark'
def sha(path):
    with Path(path).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def score(x):
    assert x.dtype==np.uint8 and x.shape[-3:]==(256,256,3)
    return ((np.uint16(765)-np.sum(x,axis=-1,dtype=np.uint16)).astype(np.float32)/np.float32(765))
def full(pair):
    rank,entry=pair
    root=ROOT/'panelcache'/('%05d'%(rank+1))
    a,b=root/'tiles.npy',root/'ref.npz'
    assert entry['rgb_tiles']==sha(a) and entry['reference']==sha(b)
    with np.load(b,allow_pickle=False)as f:y=f['code']
    tiles=np.load(a,allow_pickle=False)
    result=ev.restore(y.shape,score(tiles))
    return pm.histogram((y&7)>0,result,use=y<8)
def checked(x,y):
    score_map=score(x)
    idx=pm.encode(score_map).ravel()
    truth=y.ravel().astype(bool)
    assert len(np.unique(idx))<=766
    hist=np.stack([np.bincount(idx[~truth],minlength=pm.BINS),np.bincount(idx[truth],minlength=pm.BINS)])
    assert np.array_equal(hist,pm.histogram(y,score_map))
    return hist.astype(np.uint32)
def save(key,uid,hist,fn):
    d=np.stack(hist)
    assert len(d)==len(uid)==len(set(uid)) and d.dtype==np.uint32
    # Store nonzero grouped counts by photo. No pixel locations.
    img,score_index=np.nonzero(d.sum(1))
    counts=d[img,:,score_index]
    assert np.array_equal(counts.sum(0),d.sum((0,2)))
    dest=OUT/fn
    if not dest.exists():
        work=dest.with_suffix('.writing.npz')
        np.savez_compressed(work,plan=key,ids=uid,img=img.astype(np.uint16),bins=score_index.astype(np.uint16),counts=counts)
        work.replace(dest)
    with np.load(dest,allow_pickle=False)as f:
        assert f['plan'].item()==key and np.array_equal(f['ids'],uid)
        for field,v in [('img',img),('bins',score_index),('counts',counts)]:assert np.array_equal(f[field],v)
    info=pm.pooled(d.sum(0,dtype=np.int64))
    print(fn,len(d),round(info['budgets']['0.01']['recall']*100,6),len(img),flush=True)
    return sha(dest)
def run(mode,archive):
    assert mode in ('pilot','run')
    pilot=mode=='pilot'
    plan=dict(posthoc=True,code=sha(__file__),policy='Fixed darkness = (765 - sum of the three original channel bytes) / 765 before restoring test tiles. Use no model, learned parameter, threshold fitting, adaptation, or target distribution normalization. Ignore crowd and padding at scoring as usual. A and D retain all distinct intensity groups. C uses the original stitching and uint16 score policy.',
        scope='Five retrospective targets, first CiF 480 and DeepCrack only. Ties kept together for average precision and interpolated at 1% background FPR. For context only, compare the recovered labeled pixels with their expectation under random placement of the same number of predictions inside each photograph at that boundary. This second quantity has no matched FPR claim.')
    if pilot:tl.dump(OUT/'plan.json',plan)
    assert tl.read(OUT/'plan.json')==plan
    key=sha(OUT/'plan.json')
    panel=tl.read(ROOT/'panelcache/ready.json')
    assert len(panel['items'])==480 and panel['lock']==sha(ROOT/'freeze.json')
    if pilot:
        x=np.repeat(np.arange(256,dtype=np.uint8)[None,:,None],256,axis=0).repeat(3,axis=-1)
        assert len(np.unique(score(x)))==256 and np.all(score(x)[:,0]==1)and np.all(score(x)[:,-1]==0)
        assert len(np.unique(pm.encode(np.arange(766,dtype=np.float32)/765)))==766
        h=full((0,panel['items'][0]))
        assert tuple(h.sum(1))==(int(panel['items'][0]['mask_mass'][0]),sum(int(v)for v in panel['items'][0]['mask_mass'][1:8]))
        stamp=hashlib.sha256(h.tobytes()).hexdigest()
        del h
        tl.dump(OUT/'pilot.json',dict(plan=key,first=stamp))
        print('checked numeric transform, all intensity bins and first full-resolution histogram',flush=True)
        return
    test=tl.read(OUT/'pilot.json');assert test['plan']==key
    dest={};raw,z=m.open_archive(archive)
    with raw,z:
        for t in [*m.D,'deepcrack']:
            if t=='deepcrack':
                path=ROOT/'deep/test_grid.npz'
                assert sha(path)==tl.read(ROOT/'deep/test_manifest.json')['grid']
                with np.load(path,allow_pickle=False)as f:uid,xx,yy=f['ids'].tolist(),f['rgb'],f['masks']
            else:
                tmp=sl.items(z,t,'test')
                uid,xx,yy=tmp['ids'],tmp['rgb'],tmp['y']
                del tmp
            src=[checked(a,b)for a,b in zip(xx,yy,strict=True)]
            dest[t+'.npz']=save(key,uid,src,t+'.npz')
            del src,xx,yy
    src=[];uids=[r['meta']['uid']for r in panel['items']]
    with ThreadPoolExecutor(max_workers=3)as ex:
        for j,h in enumerate(ex.map(full,enumerate(panel['items']))):
            if j==0:assert hashlib.sha256(h.tobytes()).hexdigest()==test['first']
            src.append(h)
            if (j+1)%80==0:print('verified',j+1,flush=True)
    dest['cif.npz']=save(key,uids,src,'cif.npz')
    assert len(dest)==7
    tl.dump(OUT/'run.json',dict(plan=key,files=dest))
if __name__=='__main__':
    assert __debug__
    run(sys.argv[2],Path(sys.argv[3]))
