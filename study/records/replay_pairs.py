"""Regenerate historical training pairs on a CPU using the recorded binary eligibility regions.

Inspect an accepted pair before obtaining the two licensed inputs. The one and
verify commands compute the original six-part fingerprint. The four views are
a native and inserted photograph and their two illumination variants. The main
paired objective reads the first two. This is not a replay of teacher inference.
"""
from pathlib import Path
from functools import lru_cache
import argparse,csv,hashlib,io,json,sys

ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'pair_records'
DEFAULT='A/rank/cracktree260_to_crack500'
KEYS=('images','core','support','nuisance','placement','edge')
VIEWS=('native','inserted','native_light','inserted_light')

def require(ok,message):
    if not ok:
        raise ValueError(message)

def sha(a):
    return hashlib.sha256(a).hexdigest()

def read_rows(name):
    with (CACHE/(name+'.csv')).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))

def groups():
    rows=read_rows('recipes')
    banks=read_rows('banks')
    require(len(rows)==6400 and len(banks)==100,'incomplete records')
    bybank={}
    for z in banks:
        require(z['bank'] not in bybank and z['accepted']=='64','repeated or incomplete bank')
        bybank[z['bank']]=[]
    for r in rows:
        g=bybank[r['bank']]
        require(int(r['number'])==len(g)+1 and 2029+int(r['draw'])==int(r['seed']),'record order')
        g.append(r)
    for z in banks:
        g=bybank[z['bank']]
        h=sha(''.join(r['fingerprint']+'\n' for r in g).encode('ascii'))
        require(len(g)==64 and h==z['fingerprints_sha256'],z['bank']+' digest changed')
    return bybank

def libraries():
    global np,Image,ndi,sobel,render,rawmask
    sys.path.insert(0,str(ROOT/'core'))
    import numpy as np
    from PIL import Image
    from scipy import ndimage as ndi
    from skimage.filters import sobel
    from factorial_views import render
    from portable import rawmask

class Originals:
    """Only the named file or a matching leaf AND SHA-256 may supply input bytes."""
    def __init__(self,raw=None,image=None,mask=None):
        self.paths={'image':image,'mask':mask}
        self.tree={}
        if raw:
            require(raw.is_dir(),'raw directory not found')
            for p in raw.rglob('*'):
                if p.is_file():
                    self.tree.setdefault(p.name.casefold(),[]).append(p)
    def read(self,r,k):
        if self.paths[k] is not None:
            paths=[self.paths[k]]
        else:
            paths=self.tree.get(Path(r[k]).name.casefold(),[])
        for path in paths:
            b=path.read_bytes()
            if sha(b)==r[k+'_sha256']:
                return b
        raise ValueError('missing or byte mismatch for '+k+' '+r[k]+' expected '+r[k+'_sha256'])
    @lru_cache(maxsize=48)
    def rgb(self,uid):
        r=self.bg[uid]
        with Image.open(io.BytesIO(self.read(r,'image'))) as im:
            a=im.convert('RGB').resize((int(r['w']),int(r['h'])),Image.Resampling.BILINEAR)
            require(sha(a.tobytes())==r['rgb_sha256'],'decoded RGB mismatch for '+uid)
            return np.array(a.resize((256,256),Image.Resampling.BILINEAR),np.uint8)
    @lru_cache(maxsize=96)
    def label(self,uid):
        r=self.src[uid]
        y=rawmask(self.read(r,'mask'),uid.split('/')[0])
        size=(int(r['mw']),int(r['mh']))
        a=Image.fromarray(y.astype(np.uint8)*255).resize(size,Image.Resampling.NEAREST)
        require(sha((np.asarray(a)>0).tobytes())==r['binary_sha256'],'decoded mask mismatch for '+uid)
        return np.array(a.resize((256,256),Image.Resampling.NEAREST))>0
    def inventory(self,jobs):
        self.bg={r['background_id']:r for r in jobs}
        self.src={r['source_id']:r for r in jobs}

def digest(item):
    return sha(b''.join(item[k].tobytes() for k in KEYS))

def regenerate(row,packed,data):
    vv=packed[int(row['v_index'])]
    require(sha(vv.tobytes())==row['v_sha256'],'eligibility mask changed')
    v=np.unpackbits(vv,axis=1).astype(bool)
    x=data.rgb(row['background_id'])
    y=data.label(row['source_id'])
    item=render(x,y,v,seed=int(row['seed']),attempts=128)
    bg=v & ~ndi.binary_dilation(item['core'],iterations=3)
    e=sobel(np.asarray(Image.fromarray(x).convert('L'),np.float32)/255.)
    item['edge']=bg&(e>=np.quantile(e[bg],.8)) if bg.any() else np.zeros_like(v)
    require(np.all(item['core']<=item['support']) and np.all(item['support']<=v),'support outside valid pixels')
    actual=digest(item)
    require(actual==row['fingerprint'],'fingerprint mismatch for '+row['bank']+' record '+row['number']+' computed '+actual)
    return {k:item[k] for k in KEYS}

def save(folder,row,item):
    folder.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(folder/'training_arrays.npz',**item)
    with np.load(folder/'training_arrays.npz',allow_pickle=False) as r:
        require(digest(r)==row['fingerprint'],'saved arrays differ')
    pixels={k:v for k,v in zip(VIEWS,item['images'],strict=True)}
    pixels.update({k:item[k].astype(np.uint8)*255 for k in KEYS[1:]})
    for k,a in pixels.items():
        file=folder/(k+'.png')
        Image.fromarray(a).save(file)
        with Image.open(file) as f:
            require(np.array_equal(a,np.array(f)),'PNG mismatch '+k)
    with (folder/'receipt.json').open('x',encoding='utf8') as f:
        json.dump(dict(**row,reconstructed_sha256=digest(item)),f,indent=2)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='mode',required=True)
    sub.add_parser('list',help='list the 100 study banks')
    for k in ('inspect','one','verify'):
        q=sub.add_parser(k)
        q.add_argument('--bank',default=None if k=='verify' else DEFAULT)
        if k!='verify':
            q.add_argument('--number',type=int,default=1,help='accepted number, 1 through 64')
        if k=='one':
            q.add_argument('--image',type=Path)
            q.add_argument('--mask',type=Path)
            q.add_argument('--out',type=Path,required=True,help='new local output directory')
        if k!='inspect':
            q.add_argument('--raw',type=Path,required=k=='verify')
        if k=='verify':
            q.add_argument('--report',type=Path,required=True,help='new local JSON report')
    a=p.parse_args()
    bybank=groups()
    if a.mode=='list':
        print('\n'.join(bybank))
        return
    if a.bank is not None and a.bank not in bybank:
        p.error('unknown bank, run list')
    if a.mode!='verify':
        if a.number not in range(1,65):
            p.error('use an accepted number from 1 through 64')
        row=bybank[a.bank][a.number-1]
        if a.mode=='inspect':
            print(json.dumps(row,indent=2))
            return
        if not ((a.image and a.mask and not a.raw) or (not a.image and not a.mask and a.raw)):
            p.error('pass both --image and --mask or a single --raw directory')
        if a.out.exists():
            p.error('output directory already exists')
        tasks=[row]
        data=Originals(a.raw,a.image,a.mask)
    else:
        if a.report.exists():
            p.error('report file already exists')
        tasks=[r for k in bybank if a.bank is None or k==a.bank for r in bybank[k]]
        data=Originals(a.raw)
    libraries()
    data.inventory(tasks)
    with np.load(CACHE/'eligibility.npz',allow_pickle=False) as f:
        vv=f['v']
        require(f.files==['v'] and vv.dtype==np.uint8 and vv.shape==(5386,256,32),'eligibility layout')
    seen={}
    expected={r['bank']:r['fingerprints_sha256'] for r in read_rows('banks')}
    for i,z in enumerate(tasks,1):
        item=regenerate(z,vv,data)
        if a.mode=='one':
            save(a.out,z,item)
            print('Verified',z['bank'],z['number'],digest(item))
            return
        k=z['bank']
        seen.setdefault(k,[]).append(digest(item))
        if len(seen[k])==64:
            value=sha(''.join(h+'\n' for h in seen[k]).encode('ascii'))
            require(value==expected[k],'regenerated bank mismatch '+k)
            seen[k]=value
            print('Verified',i,'of',len(tasks),k,flush=True)
    require(len(tasks)==64*len(seen),'incomplete reconstruction')
    with a.report.open('x',encoding='utf8') as f:
        json.dump(dict(verified=len(tasks),banks=seen,images=len({z['image_sha256'] for z in tasks}),
            masks=len({z['mask_sha256'] for z in tasks}),scope='Stored binary eligibility. Source mask and target RGB only.'),f,indent=2)

if __name__=='__main__':
    main()
