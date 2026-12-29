"""Historical RDD reaggregation. The verify command uses no data-provider images.
The extract command reads the study's archived JSONL and 75 per-image CSVs.
Only relative identifiers and integer counts are carried into the evidence.
"""
from pathlib import Path
import hashlib,csv,io,sys,random,collections,itertools,json
import numpy as np
C=('D00','D10','D20')
def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,rr):
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rr[0]));w.writeheader();w.writerows(rr)
def each(d):
    return sorted(d.glob('*.json'))
def split(x):
    z=sorted(x,key=lambda r:r['annotation'])
    random.Random(20260709).shuffle(z)
    n=len(z);e=round(n*.5);q=round(n*.1)
    assert (n,e,q)==(38385,19192,3838)
    for i,r in enumerate(z):
        assert r['split']==('eval' if i<e else 'hard_calib' if i<e+q else 'adapt_train')
    assert len(set(r['uid'] for r in z))==n
    assert [r['uid'] for r in z]==[r['uid'] for r in x]
    return z[:e]
def extract(archive,records,out):
    import material as m
    out.mkdir(exist_ok=False,parents=True)
    raw,z=m.open_archive(archive)
    with raw,z:
        rr=m.records(z,'rdd2022_field')
        role=[dict(uid=r['sample_id'],split=r['split'],annotation=r['metadata']['source_annotation'].split('extracted/')[-1],
            positive_classes='|'.join(x['class'] for x in r['boxes'] if x['class'] in C),ignored_count=r['ignore_box_count']) for r in rr]
        assert all(not r['annotation'].startswith('/') for r in role)
        base=split(role)
        save(out/'rdd_roles.csv',role)
        contents={}
        keys=('detected_positive_boxes','tp_regions','fp_regions')
        for fp in each(records):
            rec=read(fp);h=rec['summary']
            data=m.read(z,rec['record'])
            assert hashlib.sha256(data).hexdigest()==h['record_sha256']
            a={r['sample_id']:r for r in csv.DictReader(io.StringIO(data.decode('utf-8-sig')))}
            assert len(a)==len(base)
            v=np.array([[int(a[u['uid']][k]) for k in keys] for u in base],np.int32)
            assert np.all((v>=0)&(v<65536))
            contents[fp.stem]=v.astype('uint16')
        assert len(contents)==75
        np.savez_compressed(out/'rdd_counts.npz',**contents)
        print('raw manifests and CSVs read',len(role),len(contents),flush=True)
    return verify(records,out,out)
def verify(records,ledger,out):
    out.mkdir(parents=True,exist_ok=True)
    with (ledger/'rdd_roles.csv').open(encoding='utf-8-sig') as f:base=split(list(csv.DictReader(f)))
    labs=[q['positive_classes'].split('|') if q['positive_classes'] else [] for q in base]
    refs=np.asarray([[c.count(t) for t in C] for c in labs],np.int64)
    alln=refs.sum(axis=1);den=refs.sum(axis=0)
    assert tuple(den)==(12927,5977,5264)
    ids={r['uid']:i for i,r in enumerate(base)}
    mixed=(refs>0).sum(axis=1)>1
    runs=[];tot=collections.Counter();classes=set()
    with np.load(ledger/'rdd_counts.npz',allow_pickle=False) as a:
        assert len(a.files)==len(each(records))==75
        for fp in each(records):
            x=read(fp);h=x['summary']
            v=a[fp.stem].astype(np.int64)
            assert v.shape==(19192,3)
            hit=v[:,0]
            assert (hit<=alln).all()
            assert hit.sum()==h['hits'] and len(hit)==h['images'] and alln.sum()==h['boxes']
            assert abs(v[:,2].mean()-h['unmatched_per_image'])<1e-11
            assert abs(hit.sum()/alln.sum()-h['recall'])<1e-11
            low=np.maximum(0,hit[:,None]-alln[:,None]+refs);up=np.minimum(refs,hit[:,None])
            partial_mixed=np.flatnonzero(mixed&(hit>0)&(hit<alln))
            assert len(partial_mixed)==len(x['replay'])==h['replayed']
            assert set(partial_mixed)=={ids[r[0]] for r in x['replay']}
            rawl,rawh=low.sum(0),up.sum(0)
            fail=fc=fr=0
            for name,seen,tp,fp0,n,tp0,origfp in x['replay']:
                i=ids[name];classes.add(name)
                assert (n,tp0,origfp)==tuple(v[i])
                assert len(set(seen))==len(seen) and all(0<=j<len(labs[i]) for j in seen)
                if len(seen)!=n:fc+=1
                if (tp,fp0)!=(tp0,origfp):fr+=1
                if (len(seen),tp,fp0)!=(n,tp0,origfp):
                    fail+=1
                    continue
                by=[labs[i][r] for r in seen]
                low[i]=up[i]=[by.count(c) for c in C]
            assert fc==h['box_count_disagreements'] and fr==h['region_disagreements']
            tot['conflict']+=fail;tot['boxes']+=fc;tot['regions']+=fr;tot['replays']+=len(partial_mixed)
            for j,t in enumerate(C):
                assert low[:,j].sum()==h[t+'_lo'] and up[:,j].sum()==h[t+'_hi']
                runs.append(dict(arm=h['arm'],source=h['source'],seed=h['seed'],category=t,n=int(den[j]),
                    lower_counts_only=rawl[j]/den[j],upper_counts_only=rawh[j]/den[j],
                    lower_conditional=low[:,j].sum()/den[j],upper_conditional=up[:,j].sum()/den[j],
                    conflicts=fail,box_conflicts=fc,region_conflicts=fr))
    assert len(classes)==3017 and len(runs)==225
    assert tot==dict(conflict=472,boxes=32,regions=470,replays=73035)
    agg=[]
    for name,t in itertools.product(['real_only','csf50k_full40k','ST','H','V6'],C):
        selected=[r for r in runs if r['arm']==name and r['category']==t]
        assert len(selected)==15
        agg.append(dict(arm=name,category=t,models=len(selected),n=selected[0]['n'],
           **{s:float(np.mean([q[s] for q in selected])) for s in ('lower_counts_only','upper_counts_only','lower_conditional','upper_conditional')},
           conflicts=sum(q['conflicts'] for q in selected)))
    save(out/'rdd_class_run.csv',runs);save(out/'rdd_class_summary.csv',agg)
    print('verified',len(base)*75,'image-model outcomes',len(classes),'unique ambiguous files',dict(tot))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use Python with assertions enabled.')
    _,mode,*paths=sys.argv
    {'extract':extract,'verify':verify}[mode](*map(Path,paths))
