"""Evaluator only. Prespecified image identities precede annotation decoding.
The primary screen uses display RGB exact hashes and 24 by 24 luminance NCC.
Training data readers do not call this module.
"""
import io,hashlib,json,os
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import numpy as np
from PIL import Image
import cif_full as cf,seal3, fingerprint_rgb as fp
from protocol_checks import fingerprint
def resolve(folder,lock,training,ref6,reftrain):
    if fingerprint(ref6)!=lock['reference_history'] or fingerprint(reftrain)!=lock['reference_train']:
        raise ValueError('changed reference set')
    if fingerprint(training/'rgb.json')!=lock['rgb_hash']:raise ValueError('changed train pool')
    train=seal3.read(training/'rgb.json')
    sites={r['site_group'] for r in train if r['site_group']}
    sites2={r['structure_group'] for r in train if r['structure_group']}
    archive=[]
    for f in [ref6,reftrain]:
        with np.load(f,allow_pickle=False) as a:archive.append((a['ids'],a['digest'],a['small']))
    ids,h,small=[np.concatenate(v) for v in zip(*archive)]
    assert len(archive[0][0])==6212 and sorted(archive[1][0].tolist())==lock['train_ids']
    known=set(h);seen=set(ids)
    resolved=[]
    for rec in cf.fixed()['test_full']:
        for meta,a in cf.rgb_only(folder/Path(rec['path']).name,rec):
            u=meta['uid']
            g=meta['pixel_sha256']
            cc=small@fp.descriptor(Image.fromarray(a))
            hit=int(np.argmax(cc))
            tag=[]
            if g in known:tag.append('identical_pixels')
            if u in seen:tag.append('identity_conflict')
            if cc[hit]>.995:tag.append('ncc_above_0.995')
            resolved.append(dict(**meta,exclude=tag,max_ncc=float(cc[hit]),nearest=str(ids[hit]),
                                 site_overlap=meta['site_group'] in sites,structure_overlap=meta['structure_group'] in sites2))
            seen.add(u);known.add(g)
        print('identity',rec['rank'],len(resolved),sum(bool(x['exclude']) for x in resolved),flush=True)
    return resolved
def encode(objects,h,w):
    from pycocotools import mask
    ref=np.zeros((h,w),np.uint8)
    for cid,pp,crowd in zip(objects['category_id'],objects['segmentation'],objects['iscrowd'],strict=True):
        if cid not in (1,2,3,4,5,6) or crowd not in (0,1):raise ValueError('unknown annotation')
        if not pp or any(len(p)<6 or len(p)%2 or not np.isfinite(p).all() for p in pp):raise ValueError('invalid polygon')
        if cid not in (2,3,4) and not crowd:continue
        obj=mask.decode(mask.merge(mask.frPyObjects(pp,h,w))).astype(bool)
        ref[obj]|=8 if crowd else 2**(cid-2)
    ref[ref>=8]=8
    return ref
def make_tiles(a):
    return np.stack([np.array(Image.fromarray(cf.crop(a,win)).resize((256,256),Image.Resampling.BILINEAR)) for win in cf.windows(*a.shape[:2])])
def crop_audit(a,ref,uid):
    im,win=cf.adaptation_crop(a,uid)
    y,x,h,w=win
    pad=np.full((1024,1024),8,np.uint8)
    pad[:h,:w]=ref[y:y+h,x:x+w]
    return im,np.asarray(Image.fromarray(pad).resize((256,256),Image.Resampling.NEAREST))
def prepare(folder,models,lockfile,training,ref6,reftrain,out):
    from panel_run import pairs
    lock=seal3.validate(lockfile,models)
    out.mkdir(exist_ok=True,parents=True)
    if not (out/'identity.json').exists():
        rows=resolve(folder,lock,training,ref6,reftrain)
        seal3.save(out/'identity.json',dict(lock=fingerprint(lockfile),checked=seal3.now(),rows=rows))
    note=seal3.read(out/'identity.json')
    assert note['lock']==fingerprint(lockfile)
    rows=note['rows']
    if sum(not x['exclude'] for x in rows)<2:raise ValueError('too few eligible')
    if (out/'ready.json').exists():
        assert seal3.read(out/'ready.json')['lock']==fingerprint(lockfile)
        return
    i=0;eligible=[]
    for rec in cf.fixed()['test_full']:
        for md,a,obj in pairs(folder,rec):
            meta=rows[i];i+=1
            assert all(meta[k]==v for k,v in md.items())
            if meta['exclude']:continue
            z=out/('%05d'%i)
            z.mkdir(exist_ok=True)
            if not (z/'record.json').exists():
                h,w=a.shape[:2]
                code=encode(obj,h,w)
                if not eligible:
                    for bits,keep in [(7,(2,3,4)),(3,(2,3)),(1,(2,))]:
                        yy,ok=cf.reference(obj,h,w,keep)
                        assert np.array_equal(yy&ok,(code&bits)>0)
                        assert np.array_equal(ok,(code==0)|((code&bits)>0))
                crop,window_ref=crop_audit(a,code,meta['uid'])
                tiles=make_tiles(a)
                np.save(z/'tiles.npy',tiles,allow_pickle=False)
                np.savez_compressed(z/'ref.npz',code=code)
                np.savez_compressed(z/'crop.npz',x=crop,code=window_ref)
                summary=dict(i=i,meta=meta,nwin=len(tiles),mask_mass=np.bincount(code.ravel(),minlength=9).tolist(),
                             tags=Counter(map(int,obj['category_id'])),rgb_tiles=fingerprint(z/'tiles.npy'),
                             reference=fingerprint(z/'ref.npz'),crop=fingerprint(z/'crop.npz'))
                seal3.save(z/'record.json',summary)
            prod=seal3.read(z/'record.json')
            assert prod['meta']==meta
            eligible.append(prod)
        print('cache',rec['rank'],i,len(eligible),sum(v['nwin'] for v in eligible),flush=True)
    assert i==len(rows) and len(eligible)==sum(not m['exclude'] for m in rows)
    seal3.save(out/'ready.json',dict(lock=fingerprint(lockfile),identity=fingerprint(out/'identity.json'),created=seal3.now(),items=eligible))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    for key in ('folder','models','lockfile','training','ref6','reftrain','out'):p.add_argument(key,type=Path)
    a=p.parse_args();prepare(**vars(a))
