"""Set up only the 4000 matched-substitution pairs in a portable project."""
from mix_design import *
import csv
def rows(path):
    with open(path,newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def inventory(kit):
    allrows=[json.loads(s) for s in (kit/'catalog/CSF-train.jsonl').read_text(encoding='utf8').splitlines() if s.strip()]
    assert all(x['split']=='train' and x['dataset']=='csf50k_full' for x in allrows)
    d={r['sample_id']:r for r in allrows}
    keys=pool_ids(list(d))
    if (kit/'mix/plan.json').exists():assert read(kit/'mix/plan.json')['ids']==keys
    images={x['uid']:x['raw'] for x in rows(kit/'overlap/rgb.csv') if x['split']=='train'}
    masks={x['uid']:x['raw_syn'] for x in rows(kit/'overlap/signatures.csv') if x['dataset']=='csf50k_full' and x['split']=='train'}
    reg=[]
    for u in keys:
        for k,h,sub in [('image',images,'images'),('label',masks,'masks')]:
            rel=Path(d[u][k])
            assert rel.parts[:-1]==('database','raw','csf50k','CSF-50K','training',sub) and rel.suffix=='.png'
            assert len(h[u])==64
            reg.append((rel,h[u]))
    assert len({r[0] for r in reg})==8000
    return reg
def stage(base,raw):
    assert (base/'CPENG9187.portable.json').is_file()
    assert sha(base/'cf-cracksynth/database/canonical/manifests/csf50k_full.jsonl')==sha(HERE/'catalog/CSF-train.jsonl')
    pairs=inventory(HERE)
    from PIL import Image
    import io
    for rel,h in pairs:
        f=(base/'cf-cracksynth'/rel).resolve()
        assert f.is_relative_to(base.resolve())
        src=raw.joinpath(*rel.parts[-3:]).resolve()
        assert src.is_relative_to(raw.resolve())
        data=src.read_bytes()
        assert hashlib.sha256(data).hexdigest()==h,rel
        if f.exists():
            # Some files were already decoded/reencoded in the 64-pair replay.
            if sha(f)!=h:
                with Image.open(f) as old,Image.open(io.BytesIO(data)) as new:
                    assert old.size==new.size==(256,256)
                    if rel.parent.name=='images':assert old.convert('RGB').tobytes()==new.convert('RGB').tobytes()
                    else:assert np.array_equal(np.asarray(old.convert('L'))>0,np.asarray(new.convert('L'))>0)
        else:
            f.parent.mkdir(parents=True,exist_ok=True)
            with f.open('xb') as fp:fp.write(data)
    print('Verified synthetic inputs',len(pairs))
if __name__=='__main__':
    if not __debug__:raise ValueError('assertions required')
    if len(sys.argv)==1:print('Records',len(inventory(HERE)))
    else:stage(*map(Path,sys.argv[1:]))
