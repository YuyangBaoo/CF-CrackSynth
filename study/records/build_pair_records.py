"""Record the teacher's binary eligibility decisions for historical pair replay.

Build with --caches pointing to a project containing the fitted training caches.
Audit a distributed copy without the caches by omitting --caches. Only the
binary eligibility mask is saved. No model, photograph or source label is copied.
"""
import argparse,csv,hashlib,io,json
from pathlib import Path
from itertools import permutations
import numpy as np

D=('cracktree260','crack500','crackls315','cfd','s2ds_crack')
ROOT=Path(__file__).resolve().parent

def check(v,why):
    if not v:
        raise ValueError(why)

def sha(a):
    return hashlib.sha256(a).hexdigest()

def csv_bytes(rows):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode('utf8')

def records(root,mix,cache,mcache):
    idx=root/'catalog/CPENG9187-INDEX.csv'
    with idx.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    ids={q['uid']:q for q in rows}
    check(len(ids)==len(rows),'duplicate UID in input map')
    for fam,order in [('A','rank'),('B','rank'),('M','rank'),('A','random'),('B','random')]:
        for s,t in permutations(D,2):
            route=s+'_to_'+t
            name='/'.join((fam,order,route))
            if fam=='M':
                sub=Path('mix','adapt',route,'M')
                log=json.loads((mix/sub/'bank.json').read_text(encoding='utf8'))['rank']
                path=mcache/sub/'rank.npz' if mcache else None
            else:
                sub=Path('models',fam,route)
                log=json.loads((root/sub/(order+'.json')).read_text(encoding='utf8'))
                path=cache/sub/(order+'.npz') if cache else None
            accepted=[q for q in log['draws'] if q['status']=='accepted']
            digest=sha((''.join(q['fingerprint']+'\n' for q in accepted)).encode('ascii'))
            check(len(accepted)==64 and digest==log['digest']==log['summary']['digest'],name+' fingerprint')
            meta=[]
            for n,z in enumerate(accepted,1):
                x,y=ids[z['bg']],ids[z['source']]
                check(x['dataset']==t and y['dataset']==s and x['role']==y['role']=='train',name+' role')
                check(z['seed']==2029+z['draw'],name+' renderer seed')
                meta.append(dict(bank=name,number=n,draw=z['draw'],seed=z['seed'],background_id=x['uid'],source_id=y['uid'],
                    image=x['source_image'],image_sha256=x['raw_image_sha'],w=x['w'],h=x['h'],rgb_sha256=x['rgb'],
                    mask=y['source_label'],mask_sha256=y['raw_mask_sha'],mw=y['w'],mh=y['h'],binary_sha256=y['binary'],
                    fingerprint=z['fingerprint']))
            yield name,digest,meta,path

def build(root,mix,dest,cache=None,mcache=None):
    summary=[]
    recipes=[]
    store=[]
    lookup={}
    if cache is None:
        with np.load(dest/'eligibility.npz',allow_pickle=False) as data:
            check(data.files==['v'],'unexpected arrays')
            stored=data['v']
            check(stored.dtype==np.uint8 and stored.ndim==3 and stored.shape[1:]==(256,32),'mask layout')
        with (dest/'recipes.csv').open(encoding='utf8',newline='') as f:
            previous=list(csv.DictReader(f))
    for name,digest,meta,path in records(root,mix,cache,mcache):
        if path is not None:
            with np.load(path,allow_pickle=False) as v:
                check(list(v['bgid'])==[q['background_id'] for q in meta],name+' background sequence')
                bits=v['placement']
        else:
            bits=stored[[int(r['v_index']) for r in previous[len(recipes):len(recipes)+64]]]
        check(bits.dtype==np.uint8 and bits.shape==(64,256,32),name+' packed masks')
        for v,rec in zip(bits,meta,strict=True):
            h=sha(v.tobytes())
            if h not in lookup:
                lookup[h]=len(store)
                store.append(v.copy())
            rec.update(v_index=lookup[h],v_sha256=h)
            recipes.append(rec)
        summary.append(dict(bank=name,accepted=len(meta),fingerprints_sha256=digest))
    check(len(summary)==100 and len(recipes)==6400,'matrix incomplete')
    if cache is not None:
        dest.mkdir(parents=True,exist_ok=False)
        np.savez_compressed(dest/'eligibility.npz',v=np.stack(store))
    else:
        check(np.array_equal(np.stack(store),stored),'mask order or count')
    for k,rows in [('recipes',recipes),('banks',summary)]:
        path=dest/(k+'.csv')
        if cache is not None:
            path.write_bytes(csv_bytes(rows))
        check(path.read_bytes()==csv_bytes(rows),k+' differs from study')
    print(len(summary),'banks,',len(recipes),'records,',len(store),'distinct eligibility masks')
    print('Distinct training inputs',len({r['image_sha256'] for r in recipes}),'photos,',len({r['mask_sha256'] for r in recipes}),'source masks')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--records',type=Path,default=ROOT)
    p.add_argument('--mix',type=Path)
    p.add_argument('--caches',type=Path)
    p.add_argument('--mixed-caches',type=Path)
    p.add_argument('--folder',type=Path,default=ROOT/'pair_records')
    a=p.parse_args()
    build(a.records,a.mix or a.records,a.folder,a.caches,a.mixed_caches or a.caches)
