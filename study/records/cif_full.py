"""Read the declared CiF full-resolution panel. No network access on import.
Fetch never decodes labels. The RGB iterator uses a projection that excludes
the object column. At evaluation, open reference polygons in a separate process.
The original Parquet contains BOTH: filesystem separation is still required.
"""
import hashlib,io,time,json,math,os
from pathlib import Path
from urllib.request import urlopen,Request
import numpy as np
from PIL import Image, ImageOps
from protocol_checks import fingerprint

RULE='CPENG-9187/v1'
BASE='https://huggingface.co/datasets/ibm-research/cif-dataset/resolve/'
REV='758cdc9295456971027ee44553c2db013a60993b'
HERE=Path(__file__).resolve().parent
def digest(x):return hashlib.sha256(x.encode()).hexdigest()
def panel(meta):
    out=dict(project='CPENG-9187',revision=REV,salt=RULE,unit='full-image shard',scheme='ascending SHA256(salt|path), then path')
    for split,n in [('train_full',8),('test_full',20)]:
        a=[x for x in meta if x['path'].startswith('data/'+split+'-') and x['path'].endswith('.parquet')]
        assert len(a)==(188 if split=='train_full' else 76)
        ordered=sorted(a,key=lambda x:(digest(RULE+'|'+x['path']),x['path']))
        out[split]=[dict(path=x['path'],size=x['size'],sha256=x['lfs']['oid'],rank=j+1)
                    for j,x in enumerate(ordered[:n])]
    q=[x for x in meta if x['path']=='data/train_full-00130-of-00188.parquet'][0]
    out['connectivity_only']=[dict(path=q['path'],size=q['size'],sha256=q['lfs']['oid'],rank=0)]
    assert q['path'] not in [a['path'] for a in out['train_full']]
    return out
def fixed():
    meta=json.loads((HERE/'cif_manifest_source.json').read_text(encoding='utf8'))
    p=panel(meta)
    assert p==json.loads((HERE/'panel.json').read_text(encoding='utf8'))
    return p
def verify(path,rec):
    if path.stat().st_size!=rec['size'] or fingerprint(path)!=rec['sha256']:
        raise ValueError('wrong file or checksum: '+path.name)
    return path
def fetch(rec,folder,tries=6):
    folder.mkdir(parents=True,exist_ok=True)
    assert rec['path'].startswith('data/') and Path(rec['path']).name==rec['path'][5:]
    dest=folder/Path(rec['path']).name
    if dest.exists():return verify(dest,rec)
    part=dest.with_suffix('.partial')
    url=BASE+REV+'/'+rec['path']
    for k in range(tries):
        offset=part.stat().st_size if part.exists() else 0
        if offset==rec['size']:break
        if offset>rec['size']:raise ValueError('oversized partial file')
        try:
            req=Request(url,headers={'Range':f"bytes={offset}-{rec['size']-1}",'Accept-Encoding':'identity'})
            with urlopen(req,timeout=90) as resp:
                if not (resp.status==206 and resp.headers.get('Content-Range','').startswith('bytes '+str(offset)+'-')
                        or resp.status==200 and offset==0):raise ValueError('range resume not honored')
                with part.open('ab') as f:
                    while True:
                        piece=resp.read(2**20)
                        if not piece:break
                        f.write(piece)
            if part.stat().st_size==rec['size']:break
        except OSError as er:
            if k+1==tries:raise OSError('download failed: '+type(er).__name__) from None
            time.sleep(2**k)
    verify(part,rec)
    part.rename(dest)
    return dest

def windows(h,w,n=1024,step=768):
    if min(h,w)<1 or step>n or step<1:raise ValueError('shape or step')
    def origin(x):
        last=max(0,x-n)
        return sorted(set(list(range(0,last+1,step))+[last]))
    return [(i,j,min(n,h-i),min(n,w-j)) for i in origin(h) for j in origin(w)]
def crop(a,win,n=1024):
    i,j,h,w=win
    part=a[i:i+h,j:j+w]
    return np.pad(part,((0,n-h),(0,n-w),(0,0)),mode='edge')
def adaptation_crop(a,uid):
    """One position per full image, before seeing predictions or masks."""
    opts=windows(*a.shape[:2])
    chosen=opts[int(digest(RULE+'|adapt|'+str(uid)),16)%len(opts)]
    rgb=crop(a,chosen)
    return np.asarray(Image.fromarray(rgb).resize((256,256),Image.Resampling.BILINEAR)),chosen
def reconstruct(a,predict,*,batch=8):
    """predict receives B x 256 x 256 x 3 and returns B x 256 x 256 probabilities.
    Calculate per-parent mean of 1024-window probabilities. No padding scored."""
    h,w=a.shape[:2]
    acc=np.zeros((h,w),np.float32)
    n=np.zeros((h,w),np.uint8)
    grid=windows(h,w)
    for start in range(0,len(grid),batch):
        g=grid[start:start+batch]
        ims=[np.array(Image.fromarray(crop(a,win)).resize((256,256),Image.Resampling.BILINEAR)) for win in g]
        pred=np.asarray(predict(np.stack(ims)),np.float32)
        if pred.shape!=(len(ims),256,256) or not np.isfinite(pred).all() or pred.min()<0 or pred.max()>1:raise ValueError('score map')
        for win,prob in zip(g,pred):
            i,j,hh,ww=win
            p=np.asarray(Image.fromarray(prob).resize((1024,1024),Image.Resampling.BILINEAR))
            acc[i:i+hh,j:j+ww]+=p[:hh,:ww]
            n[i:i+hh,j:j+ww]+=1
    assert n.min()>0
    return acc/n

def rgb_only(path,rec):
    import duckdb
    verify(Path(path),rec)
    # image_id, shape and context only. Do not project object annotations.
    con=duckdb.connect(':memory:')
    try:
        con.execute("SET threads=1")
        cur=con.execute('SELECT image_id, width, height, image.bytes, source_collection,site,structure,component_id FROM read_parquet(?) ORDER BY image_id',[str(path)])
        while True:
            r=cur.fetchone()
            if r is None:break
            uid,w,h,b,*context=r
            uid='cif/'+str(uid)
            if not b:raise ValueError('RGB payload not embedded')
            with Image.open(io.BytesIO(b)) as im:
                original_size=list(im.size)
                orientation=int(im.getexif().get(274,1))
                displayed=ImageOps.exif_transpose(im)
                if displayed.size==(w,h):
                    decision='display'
                    a=np.array(displayed.convert('RGB'))
                elif im.size==(w,h):
                    decision='raw_dimensions'
                    a=np.array(im.convert('RGB'))
                else:
                    raise ValueError('unresolved shape metadata '+uid)
            # Do not infer inspection identities from file index alone.
            raw=[str(x).strip() if x is not None else '' for x in context]
            meta=dict(uid=uid,width=w,height=h,original_size=original_size,orientation=orientation,
                   orientation_rule=decision,file_sha256=hashlib.sha256(b).hexdigest(),
                   pixel_sha256=hashlib.sha256(str((w,h)).encode()+a.tobytes()).hexdigest(),
                   shard=Path(rec['path']).stem,site_group=digest('|'.join(raw[:2])) if raw[1] else '',
                   structure_group=digest('|'.join(raw[:3])) if raw[2] else '')
            yield meta,a
    finally:con.close()

def reference(objects,h,w,keep=(2,3,4)):
    """Post-lock evaluation only. Use reference COCO polygon rasterization."""
    from pycocotools import mask
    pos=np.zeros((h,w),bool);other=pos.copy();void=pos.copy()
    if not set(keep).issubset({2,3,4}) or not keep:raise ValueError('label set')
    for c,pp,crowd in zip(objects['category_id'],objects['segmentation'],objects['iscrowd'],strict=True):
        if c not in (1,2,3,4,5,6):raise ValueError('unknown class')
        if not pp or any(len(poly)<6 or len(poly)%2 or not np.isfinite(poly).all() for poly in pp):raise ValueError('invalid polygon')
        if c not in {2,3,4} and not crowd:continue
        pixels=mask.decode(mask.merge(mask.frPyObjects(pp,h,w))).astype(bool)
        if crowd:void|=pixels
        elif c in keep:pos|=pixels
        else:other|=pixels
    return pos,~(void|(other&~pos))

def train_cache(folder,out):
    records=fixed()['train_full']
    out.mkdir(parents=True,exist_ok=False)
    ids=set();digests=set();table=[]
    for rec in records:
        path=folder/Path(rec['path']).name
        for meta,a in rgb_only(path,rec):
            if meta['uid'] in ids or meta['pixel_sha256'] in digests:raise ValueError('duplicate full image')
            ids.add(meta['uid']);digests.add(meta['pixel_sha256'])
            x,win=adaptation_crop(a,meta['uid'])
            fn=digest(meta['uid'])+'.npy'
            np.save(out/fn,x,allow_pickle=False)
            table.append(dict(**meta,crop=win,rgb=fn,rgb_hash=fingerprint(out/fn)))
    (out/'rgb.json').write_text(json.dumps(table,sort_keys=True),encoding='utf8')
    return len(table)

def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['plan','check','fetch-train','cache-train','fetch-test'])
    p.add_argument('folder',type=Path,nargs='?',default=Path('cif_shards'))
    p.add_argument('--out',type=Path);p.add_argument('--frozen',type=Path)
    args=p.parse_args()
    plan=fixed()
    if args.action=='plan':
        for k in ['train_full','test_full']:
            print(k,len(plan[k]),sum(x['size'] for x in plan[k]),'bytes')
        return
    if args.action=='check':
        r=plan['connectivity_only'][0]
        path=fetch(r,args.folder)
        print('verified RGB records',sum(1 for _ in rgb_only(path,r)))
    elif args.action=='cache-train':
        if not args.out:p.error('--out required')
        print('cached',train_cache(args.folder,args.out))
    else:
        if args.action=='fetch-test':
            if not args.frozen:p.error('use --frozen with the final signed-off run inventory from seal.py')
            from seal import validate
            validate(args.frozen)
        role='test_full' if args.action=='fetch-test' else 'train_full'
        for r in plan[role]:print(fetch(r,args.folder).name,flush=True)
if __name__=='__main__':main()
