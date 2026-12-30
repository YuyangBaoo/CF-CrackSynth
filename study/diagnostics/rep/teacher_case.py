"""Inspect a teacher mask on a real, predetermined audit crop.
The illustration uses the file closest to a 50 percent eligibility fraction
of reference-positive pixels among positive crops with at least 1,000 labelled
pixels and less than one quarter of the field labelled. No fitting.
"""
from pathlib import Path
import io,hashlib,json,sys
import numpy as np
from PIL import Image,ImageOps
B=Path(__file__).resolve().parent
def read(f):return json.loads(Path(f).read_text(encoding='utf8'))
def sha(b):return hashlib.sha256(b).hexdigest()
def render(root,folder,out):
    sys.path.insert(0,str(root/'core'))
    import duckdb,cif_full as cf,external_cache as cache
    rec=read(root/'panelresults'/'teachers.json')
    assert len(rec)==2400
    first=rec[:480]
    eligible=[k for k,r in enumerate(first) if 1000<=r['Y']<16384 and r['valid']==65536]
    index=min(eligible,key=lambda k:(abs(first[k]['YV']/first[k]['Y']-.5),first[k]['uid']))
    row=first[index];uid=row['uid'];meta=read(root/'panelcache'/'ready.json')['items'][index]['meta']
    assert meta['uid']==uid and row['source']=='cracktree260'
    with duckdb.connect(':memory:')as con:
        con.execute('SET threads=1')
        [(b,objects)]=con.execute('select image.bytes,objects from read_parquet(?) where image_id=?',[str(folder/(meta['shard']+'.parquet')),int(uid.split('/')[1])]).fetchall()
    assert meta['file_sha256']==sha(b)
    with Image.open(io.BytesIO(b))as raw:
        img=np.asarray(ImageOps.exif_transpose(raw).convert('RGB')) if meta['orientation_rule']=='display' else np.asarray(raw.convert('RGB'))
    assert sha(str((img.shape[1],img.shape[0])).encode()+img.tobytes())==meta['pixel_sha256']
    code=cache.encode(objects,*img.shape[:2])
    rgb,ref=cache.crop_audit(img,code,uid)
    im,win=cf.adaptation_crop(img,uid)
    assert np.array_equal(rgb,im)
    y=(ref&7)>0
    with np.load(B/'data'/'screen.npz')as d:
        assert d['ids'][index]==uid
        v=np.unpackbits(d['eligibility'][:,index],axis=2).astype(bool)
        for i,s in enumerate(d['sources']):
            m=v[i]&(ref<8)
            assert dict(V=int(m.sum()),Y=int(y.sum()),YV=int((m&y).sum()),uid=uid,source=s,valid=int((ref<8).sum()))==rec[480*i+index]
    meta=dict(index=index,number_of_candidates=len(eligible),record=row,crop=win,all_five=int((y&v.all(0)).sum()))
    f=B/'data'/'teacher_case.json'
    if f.exists():assert read(f)==json.loads(json.dumps(meta))
    else:f.write_text(json.dumps(meta,indent=1),encoding='utf8')
    print(meta)
    out.mkdir(exist_ok=True,parents=True)
    np.savez(out/'audit_crop.npz',raw=cf.crop(img,win),ref=ref,v=v,im=rgb)
if __name__=='__main__':render(*map(Path,sys.argv[1:]))
