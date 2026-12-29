"""Evaluation-only image screening, reference counts, and tile generation.
No score files read here. Keep full images, identity descriptors, and tiles private."""
from field_plan import *
import fingerprint_rgb as fp
from PIL import Image
import reviewload as rl
def verify_received(base):
    plan=check(base)
    assert indices(base)==plan['identity']
    f=base/'field'
    req=rd(f/'access.json');arr=rd(f/'received.json')
    assert plan['utc']<=req['utc']<=arr['utc']
    assert req['plan']==arr['plan']==sha(f/'plan.json')
    assert arr['files']=={Path(r['path']).name:r['sha256'] for r in partition()}
    for r in partition():cf.verify(base/'field_shards'/Path(r['path']).name,r)
    return plan
def previous(base,original):
    # Re-read only identifiers and RGB of the original 20 shards to make thumbnails.
    # No model, reference, operating point or score is used.
    known=rd(base/'panelcache/identity.json')['rows'];n=0
    for rec in cf.fixed()['test_full']:
        for md,x in cf.rgb_only(original/Path(rec['path']).name,rec):
            assert all(known[n][k]==v for k,v in md.items())
            yield md['uid'],md['pixel_sha256'],fp.descriptor(Image.fromarray(x))
            n+=1
    assert n==len(known)==480
def identities(base,original,training):
    lock=rd(base/'freeze.json')
    assert sha(training/'rgb.json')==lock['rgb_hash']
    old=rd(training/'rgb.json')
    sites={i['site_group'] for i in old if i['site_group']}
    structures={i['structure_group'] for i in old if i['structure_group']}
    temp=[]
    for file,n in [('historic_id.npz',6212),('train_full_id.npz',380),('field/deep_id.npz',537)]:
        with np.load(base/file,allow_pickle=False) as items:
            assert len(items['ids'])==n
            temp.extend(zip(items['ids'].tolist(),items['digest'].tolist(),items['small']))
    temp.extend(previous(base,original))
    assert len(temp)==7609
    keys=[u for u,_,_ in temp];ids=set(keys);h={v for _,v,_ in temp}
    core=np.stack([x for _,_,x in temp])
    assert core.shape==(7609,576)
    tail=[];rows=[]
    for r in partition():
        raw=base/'field_shards'/Path(r['path']).name
        for md,x in cf.rgb_only(raw,r):
            u,d=md['uid'],md['pixel_sha256']
            v=fp.descriptor(Image.fromarray(x))
            c=core@v
            if tail:c=np.concatenate([c,np.stack(tail)@v])
            j=int(np.argmax(c));reason=[]
            if u in ids:reason.append('id')
            if d in h:reason.append('pixels')
            if c[j]>.995:reason.append('NCC')
            rows.append(dict(**md,rank=r['rank'],index=len(rows),nearest=keys[j],max_ncc=float(c[j]),exclude=reason,
                    site_overlap=md['site_group'] in sites,structure_overlap=md['structure_group'] in structures))
            h.add(d);ids.add(u);keys.append(u);tail.append(v)
            if len(tail)==128:core=np.concatenate([core,np.stack(tail)]);tail=[]
        print('identity',r['rank'],len(rows),flush=True)
    assert len(set(x['shard'] for x in rows))==56
    return rows
def cells(code):
    assert code.ndim==2 and set(np.unique(code))<={0,1,2,3,4,5,6,7,8}
    v,area=rl.bins(code!=8)
    y,_=rl.bins((code&7)>0);y2,_=rl.bins((code&1)>0);y3,_=rl.bins((code&2)>0)
    assert int(y.sum())==int(((code&7)>0).sum()) and np.all((y<=v)&(v<=area))
    return dict(total=area,valid=v,union=y,class2=y2,class3=y3)
def prepare(base,original,training):
    import external_cache as cache
    from panel_run import pairs
    plan=verify_received(base)
    folder=base/'field';sid=sha(folder/'plan.json')
    assert not (folder/'ready.json').exists()
    pre=folder/'identity.json'
    if not pre.exists():
        items=identities(base,original,training)
        dump(pre,dict(plan=sid,utc=now(),rows=items))
    note=rd(pre);assert note['plan']==sid;rows=note['rows']
    assert note['utc']>=rd(folder/'received.json')['utc']
    n=0;keep=[];times=[]
    for rec in partition():
        r=rec['rank'];final=folder/'cache'/('%02d.json'%r)
        if not final.exists():
            part=[]
            for md,x,obj in pairs(base/'field_shards',rec):
                row=rows[n+len(part)]
                assert all(row[k]==v for k,v in md.items()) and row['rank']==r
                one=dict(index=row['index'],uid=row['uid'],exclude=row['exclude'])
                if not row['exclude']:
                    dest=base/'field_tiles'/('%06d.npy'%row['index'])
                    dest.parent.mkdir(exist_ok=True,parents=True)
                    tiles=cache.make_tiles(x)
                    if dest.exists():
                        assert np.array_equal(tiles,np.load(dest,allow_pickle=False))
                    else:
                        a=dest.with_suffix('.tmp.npy')
                        np.save(a,tiles,allow_pickle=False);a.replace(dest)
                    code=cache.encode(obj,*x.shape[:2])
                    if not any('tiles' in v for v in part):
                        y,valid=cf.reference(obj,*x.shape[:2])
                        assert np.array_equal(y&valid,(code&7)>0) and np.array_equal(valid,code!=8)
                    counts={k:u.astype(int).ravel().tolist() for k,u in cells(code).items()}
                    one.update(tiles=sha(dest),nwin=len(tiles),counts=counts,height=md['height'],width=md['width'])
                    del tiles,code
                part.append(one)
            dump(final,dict(plan=sid,identity=sha(pre),rank=r,entries=part))
        file=rd(final)
        assert file['identity']==sha(pre) and file['plan']==sid and file['rank']==r
        for a in file['entries']:
            row=rows[n];assert a['index']==n and row['rank']==r and row['uid']==a['uid'] and row['exclude']==a['exclude']
            if not row['exclude']:keep.append(a['index'])
            n+=1
        times.append(dict(rank=r,cache=sha(final),n=sum(not a['exclude'] for a in file['entries'])))
        print('prepared',r,n,len(keep),flush=True)
    assert n==len(rows) and len(keep)>=2
    dump(folder/'ready.json',dict(plan=sid,identity=sha(pre),utc=now(),n=n,keep=keep,shards=times))
if __name__=='__main__':
    if not __debug__:raise ValueError('assertions required')
    prepare(*map(Path,sys.argv[1:]))
