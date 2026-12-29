"""Map independently obtained original datasets to the exact training layout.
index: write a privacy-filtered relative split and reconstruction manifest.
rebuild: locate originals by filename and raw digest, verify decoded resampling
and prepare a new portable directory. No archive extraction or network access.
The optional historical CSF sensitivity also needs the archived anchor bundle.
"""
from pathlib import Path
from collections import defaultdict
import io,csv,json,hashlib,numpy as np
from PIL import Image
from scipy.io import loadmat
def sha(b):return hashlib.sha256(b).hexdigest()
def safe(f):
    p=Path(f)
    if '..' in p.parts or p.is_absolute() or ':' in f:raise ValueError('relative paths required')
    return p
class Directory:
    def __init__(self,d):
        self.root=Path(d).resolve()
    def read(self,k):
        path=(self.root/safe(k)).resolve()
        if not path.is_relative_to(self.root):raise ValueError('outside portable root')
        return path.read_bytes()
    def __enter__(self):return self
    def __exit__(self,*_):pass
    def close(self):pass
def rawmask(b,d):
    if d=='cfd':
        q=loadmat(io.BytesIO(b),simplify_cells=True)['groundTruth']['Segmentation']
        return q==2
    with Image.open(io.BytesIO(b)) as im:
        if d=='s2ds_crack':return (np.asarray(im.convert('RGB'))==255).all(2)
        return np.array(im.convert('L'))>0
def decoded(a,b,d,shape):
    with Image.open(io.BytesIO(a)) as im:x=im.convert('RGB').resize(shape,Image.Resampling.BILINEAR)
    y=Image.fromarray(rawmask(b,d).astype(np.uint8)*255).resize(shape,Image.Resampling.NEAREST)
    return x,y
def checkrow(raw,ref,d):
    with Image.open(io.BytesIO(ref[0])) as img:
        x=img.convert('RGB')
    with Image.open(io.BytesIO(ref[1])) as gt:
        mask=np.asarray(gt.convert('L'))>0
    xx,yy=decoded(*raw,d,x.size)
    out=dict(w=x.width,h=x.height,rgb=sha(x.tobytes()),binary=sha(mask.tobytes()),
             raw_image_sha=sha(raw[0]),raw_mask_sha=sha(raw[1]),same_rgb=x.tobytes()==xx.tobytes(),
             same_binary=np.array_equal(mask,np.asarray(yy)>0))
    return out
def buildidx(z,out):
    import material as m,folds
    roles={r['uid']:r for r in folds.build(z)}
    out.mkdir(parents=True,exist_ok=True)
    rows=[];csf=[]
    for d in m.D+['tut_crack','csf50k_full']:
        seq=m.records(z,d)
        if d=='csf50k_full':
            csf=[{k:r[k] for k in ('dataset','sample_id','split','image','label')} for r in seq if r['split']=='train']
            seq=sorted(csf,key=lambda r:m.sid('9187-csf-replay|'+r['sample_id']))[:64]
        for n,r in enumerate(seq):
            u=r['sample_id'];md=r.get('metadata',{})
            im=md.get('source_image',r['image']).split('cf-cracksynth/')[-1]
            lab=md.get('source_label',md.get('source_mask',r['label'])).split('cf-cracksynth/')[-1]
            safe(im);safe(lab);role=roles.get(u,{})
            pair=m.read(z,im),m.read(z,lab)
            ref=m.read(z,r['image']),m.read(z,r['label'])
            info=checkrow(pair,ref,d)
            rows.append(dict(dataset=d,uid=u,original=r['split'],role=role.get('role',r['split']),
                     key=role.get('key',u),parent=role.get('parent',u),reason=role.get('reason',''),
                     image=r['image'],label=r['label'],source_image=im,source_label=lab,**info))
            if n%500==499:print('map',d,n+1,flush=True)
        print(d,'entries',len(seq),'discrepancies',sum(not (r['same_rgb'] and r['same_binary']) for r in rows),flush=True)
    with (out/'CPENG9187-INDEX.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (out/'CSF-train.jsonl').open('x',encoding='utf8') as f:
        for row in csf:f.write(json.dumps(row)+'\n')
def rebuild(catalog,raw,out,csf=False):
    files=defaultdict(list);records=defaultdict(list)
    for path in raw.rglob('*'):
        if path.is_file():files[path.name.lower()].append(path)
    def find(k,digest):
        for p in files.get(Path(k).name.lower(),[]):
            b=p.read_bytes()
            if sha(b)==digest:return b
        raise ValueError('missing file or digest change '+k)
    out.mkdir(exist_ok=False,parents=True)
    dest=out/'cf-cracksynth'
    with (catalog/'CPENG9187-INDEX.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            d=r['dataset']
            if d=='csf50k_full' and not csf:continue
            a=find(r['source_image'],r['raw_image_sha'])
            b=find(r['source_label'],r['raw_mask_sha'])
            x,y=decoded(a,b,d,(int(r['w']),int(r['h'])))
            if sha(x.tobytes())!=r['rgb'] or sha((np.array(y)>0).tobytes())!=r['binary']:
                raise ValueError('decoded mismatch '+r['uid'])
            for role,image in [('image',x),('label',y)]:
                fpath=dest/safe(r[role]);fpath.parent.mkdir(parents=True,exist_ok=True);image.save(fpath,format='PNG')
            q=dict(sample_id=r['uid'],dataset=d,split=r['original'],image=r['image'],label=r['label'],
                   metadata=dict(source_key=r['key'],source_image=r['source_image'],source_label=r['source_label']))
            records[d].append(q)
    man=dest/'database/canonical/manifests';man.mkdir(parents=True)
    for d,rows in records.items():
        file=man/(d+'.jsonl')
        if d=='csf50k_full':file.write_bytes((catalog/'CSF-train.jsonl').read_bytes())
        else:file.write_text(''.join(json.dumps(v)+'\n' for v in rows),encoding='utf8')
    (out/'CPENG9187.portable.json').write_text(json.dumps(dict(datasets={k:len(v) for k,v in records.items()})))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('index','rebuild'))
    p.add_argument('path',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--raw',type=Path);p.add_argument('--csf',action='store_true')
    a=p.parse_args()
    if a.action=='index':
        import material as m
        raw,z=m.open_archive(a.path)
        with raw,z:buildidx(z,a.out)
    else:rebuild(a.path,a.raw,a.out,a.csf)
