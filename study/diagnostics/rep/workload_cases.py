"""Select two reach transitions without observing the photographs.
Usage: python workload_cases.py <record_root> <CiF_test_parquet_directory> [private_out]
No image files are written unless a private output path is supplied.
"""
from pathlib import Path
import hashlib,sys,json,io
import numpy as np
from operating_check import read,sha,selections,counts_for
BASE=Path(__file__).resolve().parent
def select():
    archive=BASE/'stream'/'cracktree260_0_H.npz'
    assert sha(archive)==read(archive.parent/'pilot.json')['fits'][archive.name]
    with np.load(archive,allow_pickle=False)as z:
        u=z['ids'];p=z['cells'];y=z['truth'];valid=z['valid']
    pos=y.sum((1,2))
    assert len(u)==480 and (pos>0).sum()==374
    pool=selections(p,5,'pool')
    quota=selections(p,5,'quota')
    _,a=counts_for(pool,y,valid)
    _,b=counts_for(quota,y,valid)
    res=[]
    for label,q in [('gained',(a==0)&(b>0)),('lost',(a>0)&(b==0))]:
        ids=sorted(np.flatnonzero(q),key=lambda i:(pos[i],u[i]))
        median=(len(ids)-1)//2
        j=int(ids[median])
        def own(idx):return (idx[idx//256==j]%256).tolist()
        res.append(dict(group=label,size=len(ids),rank=median+1,uid=str(u[j]),index=j,
            positive_pixels=int(pos[j]),source='cracktree260',seed=0,arm='H',pool=own(pool),quota=own(quota),pool_pixels=int(a[j]),quota_pixels=int(b[j])))
    return res
def verify(root,provider,out=None):
    from PIL import Image,ImageOps
    import duckdb
    sys.path.insert(0,str(root/'core'))
    import external_cache
    meta=read(root/'panelcache/ready.json')['items']
    records=select()
    if out:out.mkdir(parents=True,exist_ok=True)
    for rec in records:
        j=rec['index'];uid=rec['uid']
        info=meta[j]['meta']
        assert info['uid']==uid and info['orientation_rule']=='display'
        f=provider/(info['shard']+'.parquet')
        with duckdb.connect(':memory:')as conn:
            conn.execute('SET threads=1')
            [(b,obj)]=conn.execute('SELECT image.bytes,objects FROM read_parquet(?) WHERE image_id=?',[str(f),int(uid.split('/')[1])]).fetchall()
        assert hashlib.sha256(b).hexdigest()==info['file_sha256']
        with Image.open(io.BytesIO(b))as src:rgb=np.array(ImageOps.exif_transpose(src).convert('RGB'))
        h,w=rgb.shape[:2]
        assert hashlib.sha256(str((w,h)).encode()+rgb.tobytes()).hexdigest()==info['pixel_sha256']
        code=external_cache.encode(obj,h,w)
        ref=(code>0)&(code<8)
        assert int(ref.sum())==rec['positive_pixels']
        def bins(k):return np.arange(17)*k//16
        def counts(mask):
            return np.add.reduceat(np.add.reduceat(mask,bins(h)[:-1],axis=0,dtype=np.int64),bins(w)[:-1],axis=1,dtype=np.int64)
        with np.load(BASE/'stream'/'cracktree260_0_H.npz',allow_pickle=False)as z:
            assert np.array_equal(counts(ref),z['truth'][j])
            assert np.array_equal(counts(code!=8),z['valid'][j])
        if out:np.savez(out/(str(j)+'.npz'),rgb=rgb,ref=ref)
        print(uid,'pixels',int(ref.sum()),'selection verified',rec['group'])
    spec=BASE/'data/workload_cases.json'
    if spec.is_file():assert records==read(spec)
    else:
        assert out is not None
        spec.write_text(json.dumps(records,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':
    assert __debug__
    verify(*map(Path,sys.argv[1:]))
