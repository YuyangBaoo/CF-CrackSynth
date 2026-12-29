"""Recover rankings without any optimization. Historical 256-grid cohorts only.
Only the first 6*N ordered cell numbers per list, the sparse union outcomes and
reference mass per image are required for the review analysis. Exact equality to
the saved review summaries (including SHA-256 of both prefixes) is required.
"""
from pathlib import Path
import sys,hashlib,json
import numpy as np
BASE=Path(__file__).resolve().parent
if (BASE/'core').is_dir():sys.path.insert(0,str(BASE/'core'))
import reviewload as rl
NAMES=('anchor','probe','H')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def hash_index(ix):return hashlib.sha256(np.asarray(ix,dtype='<i8').tobytes()).hexdigest()
def prefix(score,cards,old):
    value=rl.scores_batch(score)
    assert old==rl.assess(value,cards)
    idx=rl.allocate(value,6)
    for k in [5,6]:assert hash_index(idx[:k*len(value)])==old[str(k)]['selected_hash']
    return idx.astype(np.int32)
def sparse(lists,cards,path,old):
    assert set(lists)==set(NAMES)
    n=len(cards);assert cards.shape==(n,16,16)
    assert cards.dtype.kind in 'iu' and cards.min()>=0 and cards.max()<=256
    for a,ix in lists.items():
        assert len(ix)==len(set(ix))==6*n and ix.min()>=0 and ix.max()<256*n
        for k in [5,6]:
            ch=ix[:k*n]
            prev=old[a][str(k)]
            assert hash_index(ch)==prev['selected_hash']
            assert int(cards.ravel()[ch].sum())==prev['captured_pixels']
    union=np.unique(np.concatenate(list(lists.values())))
    data=dict(**lists,indices=union.astype(np.int32),positive=cards.ravel()[union].astype(np.uint16),
            total_image=cards.sum((1,2)).astype(np.int32))
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        with np.load(path,allow_pickle=False) as f:
            assert sorted(f.files)==sorted(data)
            for key,v in data.items():assert np.array_equal(v,f[key])
    else:np.savez_compressed(path,**data)
    return sha(path)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def historical(archive,base,dest):
    import material as m, scorelab as ev, trainlab as tl, anchors, observer as ob, ruler
    import strong_baseline as st
    assert (base/'models/design_lock.json').is_file()
    assert not (dest/'complete.json').exists()
    models=base/'models';scores=base/'retrospective_scores'
    q=base/'strong'
    assert read(q/'ready.json')['arms']==st.ARMS
    files={};sources={}
    rowcount=0
    f,z=m.open_archive(archive)
    with f,z:
        for t in m.D:
            d=ev.items(z,t,'test')
            ref=read(scores/(t+'_sample.json'))
            assert ref['ids']==d['ids'] and ref['hash256']==ev.hashlib256(d['y'])
            for b in ('A','B'):
                for s in m.D:
                    if s==t:continue
                    folder=tl.route(models,b,s,t)
                    rd=tl.route(scores,b,s,t)
                    ready=read(folder/'complete.json')
                    for k in range(3):
                        anchors.setup(k)
                        dest0=dest/b/(s+'_to_'+t)/(str(k)+'.npz')
                        key=dest0.relative_to(dest).as_posix()
                        recA=read(folder/'anchor'/(str(k)+'.json'))
                        prev={};paths={}
                        for name in NAMES:
                            here=q/'scores'/folder.name if b=='B' and name=='probe' else rd
                            path=here/(name+'_'+str(k)+'.json')
                            old=read(path)
                            assert old['arm']==name and old['seed']==k and old['source']==s and old['target']==t
                            prev[name]=old['review']
                            paths[name]=sha(path)
                        sources[key]=paths
                        if dest0.exists():
                            with np.load(dest0,allow_pickle=False) as a:ix={name:a[name] for name in NAMES}
                        else:
                            ix={}
                            net=ruler.prepnet(tl.get_state(models,recA['model']))
                            ix['anchor']=prefix(m.predict(net,d['rgb'],batch=8),d['cards'],prev['anchor'])
                            if b=='A':
                                rec=read(folder/'observer'/(str(k)+'.json'))
                                keys=ready['analytic']
                            else:
                                rec=read(q/'fit'/folder.name/(str(k)+'.json'))
                                keys=st.ARMS
                            assert rec['model']==recA['model'] and rec['seed']==k
                            ix['probe']=prefix(ob.apply(net,d['rgb'],rec['estimate'],keys)['probe'],d['cards'],prev['probe'])
                            del net
                            net,md=ev.get_net(models,folder,ready,'H',k)
                            ix['H']=prefix(m.predict(net,d['rgb'],batch=8),d['cards'],prev['H'])
                            del net
                        files[key]=sparse(ix,d['cards'],dest0,prev)
                        rowcount+=1
                    print('recovered',b,s,t,rowcount,flush=True)
    assert rowcount==len(files)==120
    tl.dump(dest/'complete.json',dict(n=len(files),files=files,source_hashes=sources,code=sha(__file__),
            verification='exact equality with 720 previously reported list hashes and corresponding pixel sums'))
if __name__=='__main__':
    if not __debug__:raise ValueError('assertions required')
    historical(*map(Path,sys.argv[1:]))
