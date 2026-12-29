"""Separate field review experiment. No new training or calibration.
Only the complement of the original 20 CiF test shards. No pixel ROC tests here.
This is an internal time-stamped analysis plan, not a public registration.
"""
from pathlib import Path
import sys,json,itertools,datetime,hashlib,zipfile,io
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'core'))
import seal3 as sl,cif_full as cf
from protocol_checks import fingerprint as sha
rd=sl.read
now=sl.now
MODES=['anchor','H','v6_unlinked','v6','st','probe']
CON=['anchor','probe','split','spread_split']
BUDGET=[5,6]
NAMES=MODES+['per_'+a for a in MODES]+['merge','split','protected','footprint','spread_split','spread_union']
NREP=10000
SCRIPTS=['field_plan','field_cache','field_score','field_choices','field_stats','review_choice','coverage_choice','review_comparators','aggregate']
def dump(f,d):
    if f.exists():assert rd(f)==d
    else:
        f.parent.mkdir(parents=True,exist_ok=True)
        tmp=f.with_suffix('.partial')
        tmp.write_text(json.dumps(d,sort_keys=True,indent=1,allow_nan=False),encoding='utf8')
        tmp.replace(f)
def partition():
    old=cf.fixed();selected=old['test_full']
    files=[r for r in rd(cf.HERE/'cif_manifest_source.json') if r['path'].startswith('data/test_full-')]
    seq=sorted(files,key=lambda x:(cf.digest(cf.RULE+'|'+x['path']),x['path']))
    a=[dict(path=x['path'],size=x['size'],sha256=x['lfs']['oid'],rank=j+1) for j,x in enumerate(seq)]
    assert len(a)==76 and a[:20]==selected and len(set(r['path'] for r in a))==76
    return a[20:]
def design():
    return dict(id='CPENG-9187 field review',stage='after historical, original CiF and DeepCrack. Before obtaining the remaining 56 shards. No repeat of the pixel tests.',
        rationale='All retained DeepCrack test images contained a crack. Examine review choices separately on native photos, including references without crack annotations. Keep the two earlier estimates exactly as originally analyzed.',
        cohort='All remaining 56 full-image test files at the pinned revision, existing hash order then image ID. No replacement. Each shard defines one batch, regardless of size. No inference of common location within files.',
        order=partition(),revision=cf.REV,
        identity='Exclude repeated IDs, display RGB SHA-256, or 24x24 luminance correlation above 0.995 against historical+development, CiF training, the first CiF panel, DeepCrack RGB (all files) and prior entries including exclusions. Record decisions before decoding masks.',
        weights='Unchanged original CiF inventory. No adaptation, calibration or threshold selection here. All 15 real-only source/seed fits. Native 1024 tiling stride 768 and averaging as locked. No changes to orientation rules, polygon union (2,3,4) or crowd voids.',
        models=MODES,methods=NAMES,budgets=BUDGET,
        task='Assign 5*N review slots per batch (6*N sensitivity). Unthresholded average pixel score on the 16 by 16 grid per photograph. Reference masks never enter ranking. Fully void cells consume budget without a reference hit. Positive cells have >=1 reference pixel. Positive images contain at least one annotated crack pixel.',
        primary='Fraction of all positive photographs with at least one selected positive cell. Pool counts over the batches for each model. Take equal mean over the 15 fits. F=footprint minus each of four controls, 5*N only.',
        comparisons=CON,
        decision='Two-sided Bonferroni 98.75% intervals (0.00625 and 0.99375 percentile) for four comparisons. Favor directional improvement for a comparison only when the lower endpoint exceeds zero, and broad reach improvement over this family only when all pass. Precision, mass capture, other comparators and alternate workload must also be displayed. No overall optimality in the observed data follows from the worst-case guarantees.',
        uncertainty='10000 common multinomial draws of retained batches, seed 9187. Each input and output list remains whole within its own batch. Recompute ratios. Require all draws defined for a positive decision. No claim of geographic, site or temporal independence. Descriptive intervals elsewhere.',
        secondary='Cell hit fraction, captured fraction of reference mass, positive images with >=10% of crack mass captured, positive-image reach of classes 2 and 3 marginally, cell selections on empty references, area fraction and adverse-label losses vs either input list. All per-photo quotas select top q cells on each photo, independent of the pooled candidate union. Additional expected random within-photo coverage uses a hypergeometric calculation.',
        policy='F and J are unchanged. Preserve intersection and minimize worst cell loss. F next preserves the input image nominations and then reduces worst image loss. J minimizes worst image loss directly. Rank and spread controls as in the later replication. New local quota controls are unrestricted by either pooled prefix. No tuning after access.')
def deep_ref(src,f):
    from PIL import Image
    from fingerprint_rgb import descriptor,output
    files={x['source']:x for key in ('train_manifest','test_identity') for x in rd(src/(key+'.json'))['records']}
    assert len(files)==537
    meta=[]
    with zipfile.ZipFile(src/'DeepCrack.zip') as z:
        for name,r in sorted(files.items()):
            b=z.read(name)
            assert hashlib.sha256(b).hexdigest()==r['file_sha256']
            with Image.open(io.BytesIO(b)) as im:x=im.convert('RGB')
            assert hashlib.sha256(str(x.size).encode()+x.tobytes()).hexdigest()==r['image_sha256']
            meta.append((r['uid'],r['image_sha256'],descriptor(x)))
    f.parent.mkdir(exist_ok=True,parents=True)
    assert not f.exists()
    output(f,meta)
def indices(base):
    return dict(deep=sha(base/'field/deep_id.npz'),original=sha(base/'freeze.json'),previous=sha(base/'panelcache/identity.json'),
          train=sha(base/'train_full_id.npz'),historical=sha(base/'historic_id.npz'))
def scripts():return {k+'.py':sha(HERE/(k+'.py')) for k in SCRIPTS}
def check(base):
    f=base/'field/plan.json';a=rd(f)
    assert a['design']==design() and a['scripts']==scripts()
    assert a['original']==sha(base/'freeze.json') and a['core']==sl.inv()
    return a
def lock(base):
    f=base/'field/plan.json';assert not f.exists()
    assert not (base/'field/access.json').exists() and not any((base/'field_shards').glob('*.parquet'))
    ids=indices(base)
    v=sl.validate(base/'freeze.json')
    assert v['reference_history']==ids['historical'] and v['reference_train']==ids['train']
    assert rd(base/'panelcache/identity.json')['lock']==ids['original']
    assert len(rd(base/'panelcache/identity.json')['rows'])==480
    assert all(f'A/{s}_to_cif/{m}/{i}' in v['models'] for s,i,m in itertools.product(sl.D,range(3),MODES))
    dump(f,dict(utc=now(),design=design(),original=ids['original'],identity=ids,core=sl.inv(),scripts=scripts()))
    check(base)
    print(sha(f),'locked',len(partition()),sum(x['size'] for x in partition()),flush=True)
def fetch(base,jobs=3):
    from concurrent.futures import ThreadPoolExecutor,as_completed
    plan=check(base);dest=base/'field_shards';dest.mkdir(exist_ok=True,parents=True)
    access=base/'field/access.json';state=sha(base/'field/plan.json')
    if not access.exists():
        assert not list(dest.iterdir())
        dump(access,dict(plan=state,utc=now()))
    assert rd(access)['plan']==state and rd(access)['utc']>=plan['utc']
    files={};seq=partition()
    with ThreadPoolExecutor(jobs) as ex:
        running={ex.submit(cf.fetch,a,dest):a for a in seq}
        for f in as_completed(running):
            a=running[f]
            p=f.result()
            files[p.name]=a['sha256'];print('verified',len(files),a['rank'],p.name,flush=True)
    assert len(files)==56
    end=base/'field/received.json'
    if not end.exists():dump(end,dict(plan=state,utc=now(),files=files))
    assert rd(end)['files']==files
if __name__=='__main__':
    if not __debug__:raise ValueError('assertions required')
    action,base=sys.argv[1],Path(sys.argv[2]) if len(sys.argv)>2 else Path('.')
    if action=='refs':deep_ref(base/'deep',base/'field/deep_id.npz')
    elif action=='check':print(check(base)['utc'])
    elif action=='lock':lock(base)
    elif action=='fetch':fetch(base,*map(int,sys.argv[3:]))
    elif action=='inventory':print(len(partition()),sum(x['size'] for x in partition()))
    else:raise ValueError(action)
