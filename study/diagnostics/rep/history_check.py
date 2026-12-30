"""Distinguish earlier test exposure from the global setting chosen on TUT validation.

The two CSV files retain identifiers, split counts and digests, not provider inputs.
The source excerpts identify the dependency. The missing search ledger prevents
assigning a particular candidate in that sweep to a particular later weight.
"""
from pathlib import Path
from statistics import fmean
from itertools import product, combinations
from collections import Counter
import csv, re, json, sys, math

HERE=Path(__file__).resolve().parent
H=HERE/'history'
TARGETS={'cracktree260':('0.8',128,52), 'crack500':('0.3',1024,1124),
         'crackls315':('0.7',16,64), 'cfd':('0.3',512,25), 's2ds_crack':('0.5',16,27)}
METHODS='copypaste_hard4k copypaste_random4k crackgen_rrt_controlnet csf50k_full40k real_aug real_only'.split()

def rows(f):
    with f.open(encoding='utf-8-sig',newline='')as stream:
        return list(csv.DictReader(stream))

def read(f):
    return json.loads(f.read_text(encoding='utf8'))

def valid_hash(s):
    return bool(re.fullmatch('[a-f0-9]{64}',s))

def history(records=None):
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    evidence=read(H/'selection.json')
    for file in ('run_target_specific_guard_sweep.py','evaluate_checkpoint_v2_fp.py'):
        source=evidence[file]
        assert valid_hash(source['sha256'])
        for item in source['extracts']:
            assert len(item['code'])==item['end']-item['start']+1
    assert valid_hash(evidence['tut_manifest_sha256'])
    before=rows(H/'historical_fits.csv')
    keys={(x['source'],x['target'],int(x['seed']))for x in before}
    assert keys=={(s,t,i) for s,t,i in product(TARGETS,TARGETS,range(3))if s!=t}
    assert len(before)==len(keys)==60
    assert Counter(x['phase'] for x in before)=={'formal':55,'pilot':5}
    for key in ('guard_sha256','final_sha256','metrics_sha256'):
        digests={x[key] for x in before}
        assert len(digests)==60 and all(map(valid_hash,digests))
    for x in before:
        rho,cap,count=TARGETS[x['target']]
        assert x['rho']==rho and int(x['test_records'])==count
        assert int(x['cap'])==int(x['synthetic_train_records'])==int(x['cf_train_records'])==cap
        assert all(0<=float(x[k])<=1 for k in ('source_val_cut','target_dice'))
    old=fmean(float(x['target_dice'])for x in before)
    assert math.isclose(old,0.42974250866308,abs_tol=1e-14,rel_tol=0)
    print(f'Historical only: {len(before)} test results at 5 cap/weight settings. Mean Dice {old:.7f}.')
    prior=rows(H/'tut_prior.csv')
    assert {(x['method'],x['source'],int(x['seed']))for x in prior}==set(product(METHODS,TARGETS,[1,2]))
    assert len(prior)==len({x['summary_sha256'] for x in prior})==60
    assert all(valid_hash(x['summary_sha256']) and x['split']=='test'and x['records']=='282'for x in prior)
    if records is None:
        return
    ledger=records/'original_v6_ledger.csv'
    if ledger.exists():
        entries=rows(ledger)
        index={x['sha256']:x for x in entries}
        assert len(index)==len(entries)==90
        for x in before:
            match=index[x['guard_sha256']]
            assert all(match[k]==x[k]for k in ('source','target','seed','phase','synthetic_train_records','cf_train_records'))
            assert match['max_cf_samples']==x['cap']
        print('Linked all 60 earlier fits to training digests in original_v6_ledger.csv.')
    data=rows(records/'catalog/CPENG9187-INDEX.csv')
    subset=[x for x in data if x['dataset']=='tut_crack']
    assert Counter(v['role'] for v in subset)==dict(train=979,val=139,test=282,quarantine=8)
    assert all(x['original']==x['role']or(x['original']=='train'and x['role']=='quarantine')for x in subset)
    assert all(x['reason']=='rgb_similarity_screen'for x in subset if x['role']=='quarantine')
    for key in ('raw_image_sha','rgb','binary','raw_mask_sha'):
        parts=[{x[key]for x in subset if x['role']==k}for k in ('train','val','test')]
        assert list(map(len,parts))==[979,139,282]
        others={x[key]for x in data if x['dataset']in TARGETS}
        assert all(valid_hash(s)for group in [*parts,others]for s in group)
        assert all(a.isdisjoint(b)for a,b in combinations(parts,2))
        assert not ((parts[0]|parts[1])&others)
    grid=rows(records/'dev/grid.csv')
    assert len(grid)==45 and all(x['role']=='development_validation'for x in grid)
    groups={(int(x['cap']),float(x['rho']))for x in grid}
    assert groups==set(product([64,128,256],[0.,.25,.5,.75,1.]))
    result={}
    for k,rho in groups:
        g=[x for x in grid if int(x['cap'])==k and float(x['rho'])==rho]
        assert sorted(x['seed'] for x in g)==['0','1','2']
        assert all(int(x['npos'])+int(x['nneg'])==139*256*256 for x in g)
        result[k,rho]=fmean(float(x['recall_at_fpr_1pct'])for x in g)
    m=max(result.values())
    chosen=min(k for k,v in result.items()if m-v<=.001)
    decision=read(records/'dev/selection.json')
    assert chosen==(64,1.)==(decision['cap'],decision['rho'])
    assert abs(result[chosen]-decision['selected_mean'])<1e-12
    print('60 earlier TUT test summaries cover 282 files each. New selection used 139 validation images.')
    print('Checked the recorded image and mask digests across splits. No exact TUT development match in the five historical collections.')

if __name__=='__main__':
    history(Path(sys.argv[1])if len(sys.argv)>1 else HERE.parents[1]/'records')
