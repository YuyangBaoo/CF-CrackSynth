"""Check CSF-50K for exact RGB duplicates. Test metrics remain unchanged."""
from pathlib import Path
import hashlib,csv,sys,io,collections,json
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent/'core'))
from mask_overlap import sha,write
def table(f):
    with f.open(encoding='utf8') as fp:return list(csv.DictReader(fp))
def gather(history,folder,*catalog):
    if not catalog:
        import material as m
        p,z=m.open_archive(history)
        with p,z:
            for r in m.records(z,'csf50k_full'):
                yield r,m.read(z,r['image'])
    else:
        cat,=catalog
        with (cat/'CSF-train.jsonl').open(encoding='utf8') as f:rr=[json.loads(s) for s in f]
        rr+=table(cat/'CSF-validation-test.csv')
        for r in rr:
            p=Path(r['image'])
            assert p.parent.parent.name in ['training','testing','validation'] and p.parent.name=='images' and p.suffix=='.png'
            raw=history.joinpath(*p.parts[-3:]).read_bytes()
            if 'image_file_sha' in r:assert r['image_file_sha']==sha(raw)
            yield r,raw
def scan(history,folder,*catalog):
    out=[]
    for r,b in gather(history,folder,*catalog):
        with Image.open(io.BytesIO(b)) as im:
            assert im.size==(256,256)
            rgb=im.convert('RGB').tobytes()
        out.append(dict(uid=r['sample_id'],split=r['split'],raw=sha(b),rgb=sha(rgb)))
        if len(out)%2500==0:print(len(out),flush=True)
    assert len(out)==50000
    write(folder/'rgb.csv',out)
def merged(src):
    masks={r['uid']:r for r in table(src/'signatures.csv') if r['dataset']=='csf50k_full'}
    images=table(src/'rgb.csv');rows=[]
    assert len(masks)==len(images)==len(set(r['uid'] for r in images))==50000
    for r in images:
        m=masks[r['uid']]
        assert r['split']==m['split']
        rows.append(dict(**m,raw_image=r['raw'],rgb=r['rgb'],pair=r['rgb']+m['direct']))
    return rows
def summary(src,out):
    rows=merged(src)
    out.mkdir(parents=True,exist_ok=True)
    result=[];flags={}
    for role in ('val','test','train','all'):
        selected=[r for r in rows if r['split']==role or role=='all']
        for k in ('raw_syn','direct','orbit','rgb','pair'):
            lookup={r[k] for r in rows if r['split']=='train'}
            val={r[k] for r in rows if r['split']=='val'}
            d=collections.Counter(r[k] for r in selected)
            result.append(dict(group=role,key=k,n=len(selected),distinct=len(d),peak=max(d.values()),
                      in_train=sum(d[x] for x in lookup),in_val=sum(d[x] for x in val),
                      in_train_or_val=sum(d[x] for x in lookup|val),in_both=sum(d[x] for x in lookup&val)))
            if role=='test':
                for r in selected:
                    flag=flags.setdefault(r['uid'],dict(uid=r['uid']))
                    flag[k+'_train']=int(r[k] in lookup);flag[k+'_val']=int(r[k] in val)
                    flag[k+'_test_frequency']=d[r[k]]
    write(out/'duplicate_counts.csv',result);write(out/'overlap_flags.csv',list(flags.values()))
if __name__=='__main__':
    assert __debug__
    (scan if sys.argv[1]=='scan' else summary)(*map(Path,sys.argv[2:]))
