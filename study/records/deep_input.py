"""Two stages of access to the original Liu et al. DeepCrack data release.
The sole training request is exactly the contiguous span of the 300 train_img JPEGs.
The test and mask bytes precede and follow this span in the ZIP and are not requested.
The ZIP containing other folders is retrieved only for a sealed replication.
"""
from pathlib import Path
import re,io,json,datetime,hashlib,zipfile,urllib.request,sys,os,struct,time
import numpy as np
from PIL import Image
BASE=Path(__file__).resolve().parent
if (BASE/'core').is_dir():sys.path.insert(0,str(BASE/'core'))
from fingerprint_rgb import descriptor
COMMIT='8202a60701068645c883ed68b95fd3f30914d90c'
URL=f'https://raw.githubusercontent.com/yhlleo/DeepCrack/{COMMIT}/dataset/DeepCrack.zip'
TOTAL=67708808;BEGIN=40070969;END=66986079;CENTRAL=67610791
BLOB='55ea85396dd02f639ca3da89835f616f74bd496c'
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,d):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('x',encoding='utf8') as f:json.dump(d,f,sort_keys=True,ensure_ascii=False,indent=1,allow_nan=False)
def get(a,b):
    assert (a,b) in [(CENTRAL,TOTAL),(BEGIN,END),(0,TOTAL)]
    for it in range(4):
        try:
            req=urllib.request.Request(URL,headers={'Range':f'bytes={a}-{b-1}','Accept-Encoding':'identity','User-Agent':'Academic reproducibility'})
            with urllib.request.urlopen(req,timeout=90) as res:
                if res.status==200 and (a,b)==(0,TOTAL):pass
                elif res.status!=206 or res.getheader('Content-Range')!=f'bytes {a}-{b-1}/{TOTAL}':
                    raise ValueError('Byte-range request was not honored. Refuse other bytes.')
                data=res.read()
            assert len(data)==b-a
            return data
        except OSError as error:
            if it>=3:raise
            time.sleep(2+it)
def parent(s):return re.sub(r'-[0-9]+$','',Path(s).stem.lower())
def roster(z,role):
    items=[v.filename for v in z.infolist() if v.filename.startswith(role+'_img/') and v.filename.endswith('.jpg')]
    assert len(items)==len(set(items))=={'train':300,'test':237}[role]
    return sorted(items)
def rgb_info(z,f):
    b=z.read(f)
    with Image.open(io.BytesIO(b)) as im:
        ori=im.getexif().get(274,1)
        if ori!=1:raise ValueError('Unexpected display rotation')
        x=im.convert('RGB')
    a=np.array(x.resize((256,256),Image.Resampling.BILINEAR))
    r=dict(uid='liudeep/'+f,source=f,parent='liudeep/'+parent(f),size=list(x.size),file_sha256=sha(b),
        image_sha256=sha(str(x.size).encode()+x.tobytes()),grid_sha256=sha(a.tobytes()))
    return r,a,descriptor(x)
class Screen:
    def __init__(self,refs):
        self.h=set();self.grid=set();self.images=[];self.ids=[];self.loaded=0
        for fn in refs:
            with np.load(fn,allow_pickle=False) as r:
                self.ids.extend(r['ids'].tolist());self.images.extend(r['small']);self.h.update(r['digest'].tolist())
        self.table=None
    def check(self,r,g,*,append=True):
        if self.table is None:
            self.table=np.empty((len(self.images)+600,len(g)),np.float32)
            self.loaded=len(self.images);self.table[:self.loaded]=np.stack(self.images)
        sim=self.table[:self.loaded]@g
        h=int(np.argmax(sim))
        reasons=[]
        if r['image_sha256'] in self.h:reasons.append('repeated_RGB')
        if r['grid_sha256'] in self.grid:reasons.append('repeated_grid')
        if sim[h]>.995:reasons.append('thumbnail_NCC')
        r.update(exclude=reasons,nearest=self.ids[h],NCC=float(sim[h]))
        if append:
            self.h.add(r['image_sha256']);self.grid.add(r['grid_sha256'])
            self.ids.append(r['uid']);self.table[self.loaded]=g;self.loaded+=1
        return r
def training(dest,history):
    if (dest/'train_manifest.json').exists():raise FileExistsError('training record exists')
    dest.mkdir(exist_ok=True,parents=True)
    raw=dest/'train_fraction.bin';directory=dest/'directory.bin'
    if not directory.exists():directory.write_bytes(get(CENTRAL,TOTAL))
    meta=directory.read_bytes();assert len(meta)==TOTAL-CENTRAL
    buff=io.BytesIO(bytes(CENTRAL)+meta)
    with zipfile.ZipFile(buff) as z:
        assert z.getinfo('train_img/').header_offset==BEGIN and z.getinfo('train_lab/').header_offset==END
        ti=roster(z,'train');te=roster(z,'test')
        assert all(BEGIN<=z.getinfo(s).header_offset<END for s in ti)
        assert all(z.getinfo(s).header_offset<BEGIN for s in te)
        denied={parent(s) for s in te}
    if not raw.exists():raw.write_bytes(get(BEGIN,END))
    block=raw.read_bytes();assert len(block)==END-BEGIN
    buff.seek(BEGIN);buff.write(block);buff.seek(0)
    screen=Screen([history]);records=[];x=[];ids=[];gs=[]
    with zipfile.ZipFile(buff) as z:
        for f in ti:
            r,a,g=rgb_info(z,f)
            screen.check(r,g)
            if parent(f) in denied:r['exclude'].append('test_name_family')
            records.append(r);gs.append(g)
            if not r['exclude']:ids.append(r['uid']);x.append(a)
    assert len(ids)>=64
    np.savez_compressed(dest/'train_rgb.npz',ids=np.asarray(ids),rgb=np.stack(x))
    np.savez_compressed(dest/'train_index.npz',ids=np.array([r['uid']for r in records]),
        digest=np.array([r['image_sha256']for r in records]),small=np.stack(gs))
    j=dict(stage='train_RGB_only',utc=utc(),repository='yhlleo/DeepCrack',revision=COMMIT,
        archive_git_blob=BLOB,history=digest(history),train_span=[BEGIN,END],central=digest(directory),train_span_sha256=digest(raw),
        rgb=digest(dest/'train_rgb.npz'),index=digest(dest/'train_index.npz'),
        records=records,selected=ids,test_metadata_count=len(te),test_families=len(denied),code=digest(__file__))
    save(dest/'train_manifest.json',j)
    print('training images',len(ti),'selected',len(ids),'held-out names',len(te),'families',len(denied))
def test(dest,history,seal):
    # Retrieving the full ZIP is a post-seal action.
    from deep_lock import validate
    inv=validate(seal,review=True)
    if (dest/'test_manifest.json').exists():raise FileExistsError('test manifest exists')
    record=read(dest/'train_manifest.json')
    assert record['code']==digest(__file__) and inv['training']==digest(dest/'train_manifest.json')
    assert record['history']==digest(history) and record['index']==digest(dest/'train_index.npz')
    started=dest/'input_started.json'
    if not started.exists():save(started,dict(start=utc(),lock=digest(seal)))
    assert read(started)['lock']==digest(seal)
    file=dest/'DeepCrack.zip'
    if not file.exists():file.write_bytes(get(0,TOTAL))
    data=file.read_bytes();assert len(data)==TOTAL
    assert hashlib.sha1(f'blob {TOTAL}\0'.encode('ascii')+data).hexdigest()==BLOB
    assert sha(data[BEGIN:END])==record['train_span_sha256'] and sha(data[CENTRAL:])==record['central']
    screen=Screen([history,dest/'train_index.npz'])
    screen.grid={r['grid_sha256'] for r in record['records']}
    events=[];samples=[];names=[];labels=[]
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        te=roster(z,'test')
        assert not ({r['parent'] for r in record['records'] if not r['exclude']}&{'liudeep/'+parent(f) for f in te})
        for f in te:
            r,a,g=rgb_info(z,f);screen.check(r,g)
            events.append(r)
            if not r['exclude']:samples.append(a);names.append(r['uid'])
        identity=dest/'test_identity.json'
        if not identity.exists():save(identity,dict(lock=digest(seal),before_labels=utc(),records=events))
        assert read(identity)['records']==events and read(identity)['lock']==digest(seal)
        for r in events:
            if r['exclude']:continue
            name='test_lab/'+Path(r['source']).stem+'.png'
            b=z.read(name)
            with Image.open(io.BytesIO(b)) as im:
                assert list(im.size)==r['size']
                y=im.convert('L').resize((256,256),Image.Resampling.NEAREST)
            labels.append(np.array(y)>0)
            r.update(mask_path=name,mask_sha256=sha(b),positives=int(labels[-1].sum()))
    np.savez_compressed(dest/'test_grid.npz',ids=np.asarray(names),rgb=np.stack(samples),masks=np.stack(labels))
    report=dict(utc=utc(),lock=digest(seal),original=digest(file),index=digest(identity),grid=digest(dest/'test_grid.npz'),records=events)
    save(dest/'test_manifest.json',report)
    print('verified holdout',len(names))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    if sys.argv[1]=='train':training(*map(Path,sys.argv[2:]))
    elif sys.argv[1]=='test':test(*map(Path,sys.argv[2:]))
    else:raise ValueError('train or test')
