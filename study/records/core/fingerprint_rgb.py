"""Identity descriptors, independent of annotations and model predictions."""
import numpy as np, hashlib,json,io
from pathlib import Path
from PIL import Image
def descriptor(im):
    g=np.array(im.convert('L').resize((24,24),Image.Resampling.BILINEAR),dtype='float32').ravel()
    g-=g.mean()
    return g/max(1.e-6,float(np.linalg.norm(g)))
def output(dest,rows):
    ids,h,desc=zip(*rows)
    if len(set(ids))!=len(ids):raise ValueError('indices')
    np.savez_compressed(dest,ids=np.array(ids),digest=np.array(h),small=np.stack(desc))
def historical(z,out):
    import material as m
    result=[]
    for d in m.D+['tut_crack']:
        for r in m.records(z,d):
            with Image.open(io.BytesIO(m.read(z,r['image']))) as im:
                x=im.convert('RGB')
                h=hashlib.sha256(str(x.size).encode()+x.tobytes()).hexdigest()
                result.append((r['sample_id'],h,descriptor(x)))
        print('identities',d,len(result),flush=True)
    output(out,result)
def train(shards,cache,out):
    import cif_full as cf
    rows=[]
    cache=json.loads((cache/'rgb.json').read_text(encoding='utf8'))
    for r in cf.fixed()['train_full']:
        for meta,a in cf.rgb_only(shards/Path(r['path']).name,r):
            im=Image.fromarray(a)
            rows.append((meta['uid'],meta['pixel_sha256'],descriptor(im)))
            if meta['pixel_sha256']!=cache[len(rows)-1]['pixel_sha256']:raise ValueError('train RGB order')
        print('identities',r['rank'],len(rows),flush=True)
    assert len(rows)==len(cache)
    output(out,rows)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['historical','train'])
    p.add_argument('path',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--cache',type=Path)
    a=p.parse_args()
    if a.action=='train':train(a.path,a.cache,a.out)
    else:
        import material as m
        f,z=m.open_archive(a.path)
        with f,z:historical(z,a.out)
