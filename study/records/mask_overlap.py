"""Exact D4-equivalence of binary masks on the 256x256 analysis grid.
No RGB images, predictions or adaptation code. No ancestry inference."""
from pathlib import Path
import csv,sys,io,json,hashlib,collections
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent/'core'))
REAL=['cracktree260','crack500','crackls315','cfd','s2ds_crack','tut_crack']
S='csf50k_full'
def sha(x):return hashlib.sha256(x).hexdigest()
def signature(raw):
    with Image.open(io.BytesIO(raw)) as im:
        size=im.size
        m=np.asarray(im.convert('L').resize((256,256),Image.Resampling.NEAREST))>0
    a=np.packbits(m,axis=1).tobytes()
    # transpose once, then flip axes to cover the eight symmetries of a square
    b=min(np.packbits(z[::x,::y],axis=1).tobytes() for z in (m,m.T) for x in (-1,1) for y in (-1,1))
    return dict(w=size[0],h=size[1],positive=int(m.sum()),direct=sha(a),orbit=sha(b))
def archive(z):
    import material as m
    for d in REAL+[S]:
        for r in m.records(z,d):
            yield d,r['sample_id'],r['split'],m.read(z,r['label'])
def portable(z,cat,raw):
    import material as m
    for d in REAL:
        for r in m.records(z,d):
            yield d,r['sample_id'],r['split'],m.read(z,r['label'])
    with (cat/'CSF-train.jsonl').open(encoding='utf8') as f:
        rr=[json.loads(s) for s in f]
    with (cat/'CSF-validation-test.csv').open(encoding='utf-8-sig') as f:rr+=list(csv.DictReader(f))
    for r in rr:
        p=Path(r['label'])
        assert p.parent.name=='masks' and p.name.endswith('.png') and p.parent.parent.name in ['training','validation','testing']
        b=raw.joinpath(*p.parts[-3:]).read_bytes()
        if 'label_file_sha' in r:assert r['label_file_sha']==sha(b)
        yield S,r['sample_id'],r['split'],b
def write(path,arr):
    with path.open('x',encoding='utf8',newline='') as f:
        c=csv.DictWriter(f,fieldnames=list(arr[0]));c.writeheader();c.writerows(arr)
def collect(history,out,*extra):
    import material as m
    part,z=m.open_archive(history)
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    with part,z:
        for d,u,k,b in (portable(z,*extra) if extra else archive(z)):
            row=dict(dataset=d,uid=u,split=k,**signature(b))
            if d==S:
                assert (row['w'],row['h'])==(256,256)
                row['raw_syn']=sha(b)
            else:row['raw_syn']=''
            rows.append(row)
            if len(rows)%5000==0:print(len(rows),d,flush=True)
    write(out/'signatures.csv',rows)
    print(len(rows),'signatures')
def summary(src,out):
    with (src/'signatures.csv').open(encoding='utf8') as f:rows=list(csv.DictReader(f))
    assert len(set(x['uid'] for x in rows))==len(rows)==56212
    groups=collections.defaultdict(list)
    for r in rows:
        d=r['dataset'];flag=d==S
        groups[S+'_'+r['split'] if flag else d].append(r)
        groups['synthetic' if flag else 'historical_plus_dev'].append(r)
        if not flag and d!=REAL[-1]:groups['historical'].append(r)
    assert [len(groups[S+'_'+k]) for k in ('train','val','test')]==[40000,5000,5000]
    a=[];b=[]
    for g,v in groups.items():
        a.append(dict(group=g,n=len(v),blank=sum(int(r['positive'])==0 for r in v),
              lt16=sum(int(r['positive'])<16 for r in v),distinct=len(set(r['direct'] for r in v)),
              distinct_d4=len(set(r['orbit'] for r in v)),min_pos=min(int(r['positive']) for r in v)))
        for h,t in groups.items():
            if g==h:continue
            for k in ('direct','orbit'):
                ids=set(r[k] for r in t)
                sl=[r for r in v if r[k] in ids]
                b.append(dict(group=g,reference=h,match=k,n=len(v),matched=len(sl),
                      nonblank=sum(int(r['positive'])>0 for r in sl),atleast16=sum(int(r['positive'])>=16 for r in sl)))
    out.mkdir(parents=True,exist_ok=True)
    write(out/'mask_counts.csv',a);write(out/'mask_pairs.csv',b)
if __name__=='__main__':
    assert __debug__
    (collect if sys.argv[1]=='collect' else summary)(*map(Path,sys.argv[2:]))
