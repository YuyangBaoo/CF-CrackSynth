"""Rebuild four illustrations from IBM CiF releases and frozen model outputs.
Use the numerical archive for study metadata. This script includes no photographs.
"""
from pathlib import Path
import sys,io,json,hashlib
import numpy as np
from PIL import Image,ImageOps
from choose_cases import choose,METHODS
HERE=Path(__file__).resolve().parent
def restore(shape,tiles):
    import cif_full as cf
    h,w=shape
    r=np.zeros(shape,np.float32)
    n=np.zeros(shape,np.uint8)
    for (i,j,hh,ww),layer in zip(cf.windows(h,w),tiles,strict=True):
        p=np.asarray(Image.fromarray(layer).resize((1024,1024),Image.Resampling.BILINEAR))
        r[i:i+hh,j:j+ww]+=p[:hh,:ww]
        n[i:i+hh,j:j+ww]+=1
    assert n.min()>0
    r/=n
    return r
def sha(x):return hashlib.sha256(x).hexdigest()
def read(f):return json.loads(Path(f).read_text(encoding='utf8'))
def case_data(item,meta,folder,scores):
    import duckdb, external_cache as cache
    uid=item['uid'];i=item['zero_index']
    p=folder/(meta['shard']+'.parquet')
    assert meta['uid']==uid
    with duckdb.connect(':memory:')as con:
        con.execute('SET threads=1')
        [(b,obj)]=con.execute('SELECT image.bytes, objects FROM read_parquet(?) WHERE image_id=?',[str(p),int(uid.split('/')[1])]).fetchall()
    assert sha(b)==meta['file_sha256']
    with Image.open(io.BytesIO(b)) as src:
        assert meta['orientation_rule']=='display'
        rgb=np.array(ImageOps.exif_transpose(src).convert('RGB'))
    h,w=rgb.shape[:2]
    assert sha(str((w,h)).encode()+rgb.tobytes())==meta['pixel_sha256']
    ref=cache.encode(obj,h,w)
    y=(ref&7)>0
    assert y.sum()==item['pos'] and (ref==0).sum()==item['neg']
    masks=[];keys={}
    for a,arm in enumerate(METHODS):
        fname='cracktree260_0_'+arm+'_%03d.npz'%i
        with np.load(scores/fname,allow_pickle=False)as inp:
            tiles=inp['scoretiles']
            assert tiles.dtype==np.float32 and np.isfinite(tiles).all() and tiles.min()>=0 and tiles.max()<=1
            keys[arm]=sha(tiles.tobytes())
            p=restore((h,w),tiles)>=item['t']
            if 'code'in inp:
                assert np.array_equal(ref,inp['code']) and np.array_equal(p,np.unpackbits(inp['mask'],axis=1)[:,:w])
            assert np.count_nonzero(p&y)==item['tp'][a] and np.count_nonzero(p&(ref==0))==item['fp'][a]
            masks.append(p)
    return rgb,ref,np.stack(masks),keys
def verify(root,folder,scores,store=None):
    sys.path.insert(0,str(root/'core'))
    items=choose(root)
    assert items==read(HERE/'data/cases.json')
    reference=read(root/'panelcache/ready.json')['items']
    dx=[]
    for item in items:
        i=item['zero_index']
        meta=reference[i]['meta']
        rgb,ref,p,keys=case_data(item,meta,folder,scores)
        valid=ref!=8
        add=int((p[2]&~p[1]&valid).sum());lost=int((p[1]&~p[2]&valid).sum())
        assert add-lost==sum(row[2]-row[1]for row in (item['tp'],item['fp']))
        dx.append(dict(uid=item['uid'],sha256=keys,after_pairing_added=add,after_pairing_removed=lost))
        if store:
            store.mkdir(parents=True,exist_ok=True)
            np.savez(store/('%03d.npz'%i),rgb=rgb,ref=ref,p=p)
        print(item['uid'],rgb.shape,add,lost,flush=True)
    target=HERE/'data/case_check.json'
    if target.is_file():assert read(target)==dx
    else:target.write_text(json.dumps(dx,indent=2),encoding='utf8')
if __name__=='__main__':
    assert __debug__
    verify(*map(Path,sys.argv[1:]))
