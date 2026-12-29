"""Extend the rerun interface without changing any locked scientific source.
The prior C manifest beside the code is a fixed provenance parent of D.
A new D run records its own times and training-manifest fingerprint.
"""
from pathlib import Path
import datetime,json,hashlib,os,zipfile
HERE=Path(__file__).resolve().parent
STEPS=['restore','roles','exact-queues','link-pilot','link-full','edit-pilot','edit-full','mix-input','mix-restore','mix-pilot','mix-full','public-pilot','public-full','review-history',
       'deep-train-input','deep-smoke','deep-fit','deep-seal','deep-test-input',
       'deep-score','deep-tables','review-tables','field-seal','field-input','field-score','field-tables']
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def weights(path,project,b):
    base=project if b=='A' else project/'data'
    if b=='B' and not (base/'CPENG9187.portable.json').is_file():raise ValueError('Run data --csf first')
    inventory=read(HERE/'record'/('weights_'+b+'.json'))
    assert path.stat().st_size==inventory['size'] and sha(path)==inventory['sha256']
    with zipfile.ZipFile(path) as z:
        assert sorted(z.namelist())==sorted(inventory['files'])
        for k,h in inventory['files'].items():
            f=(base/k).resolve()
            assert f.is_relative_to(base.resolve())
            if f.exists():
                assert sha(f)==h,'Different file at '+str(f)
                continue
            payload=z.read(k)
            assert hashlib.sha256(payload).hexdigest()==h
            f.parent.mkdir(exist_ok=True,parents=True)
            with f.open('xb') as dest:dest.write(payload)
    print('Verified',b,len(inventory['files']),'entries')
def plan(d):
    print('Prepare a newly dated copy of the fixed D design',flush=True)
    path=d/'followup_plan.json'
    current=read(d/'train_manifest.json');old=read(HERE/'deep/train_manifest.json')
    # Exact data identity, roles and selected names required. Do not backdate reruns.
    for k in ['stage','revision','archive_git_blob','central','train_span','train_span_sha256','selected',
              'test_metadata_count','test_families','code']:
        assert current[k]==old[k],k
    assert len(current['records'])==len(old['records'])
    for a,b in zip(current['records'],old['records'],strict=True):
        for k in ['uid','source','file_sha256','image_sha256','parent','exclude']:
            assert a[k]==b[k],(a['uid'],k)
    original=HERE/'deep/followup_plan.json'
    data=read(original)
    data['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    data['inputs']['deep/train_manifest.json']=sha(d/'train_manifest.json')
    data['rerun_of']=sha(original)
    with path.open('x',encoding='utf8') as f:json.dump(data,f,allow_nan=False,indent=2)
def execute(a,root,call):
    s=a.step;data=root/'data';anchors=root/'A';dev=HERE/'dev'
    md=root/'models';prior=root/'retrospective_scores';an=root/'analysis'
    hist=root/'historic_id.npz';d=root/'deep'
    if s=='restore':
        if not a.checkpoint:raise ValueError('Use --checkpoint for a supplied zip')
        if a.commands:return print('Verify and extract the selected weight archive under',root)
        return weights(a.checkpoint.resolve(),root,a.branch)
    if a.branch!='A':raise ValueError('Use default branch. Paired stages cover both source families automatically.')
    if s=='roles':
        for phase in ['pilot','run']:
            call('role_fit',phase,data,anchors,md,dev,root/'roles')
            call('role_score',phase,data,prior,root/'roles')
        return call('role_stats',root,an/'roles')
    if s=='exact-queues':
        for phase in ['pilot','run']:call('exact_queue',phase,data,root,min(a.workers,12))
        call('exact_stats',root,an/'exact')
        return call('common_grid',root,an/'exact')
    if s in ['link-pilot','link-full']:
        call('link_control','pilot' if s=='link-pilot' else 'run',data,anchors,md,dev,root/'links',prior)
        if s=='link-full':call('link_stats',root,an/'links')
        return
    if s in ['edit-pilot','edit-full']:
        call('edit_control','pilot' if s=='edit-pilot' else 'run',data,anchors,md,dev,root/'edit',prior)
        if s=='edit-full':call('edit_stats',root,an/'edit')
        return
    if s in ['public-pilot','public-full']:
        if not a.checkpoint:raise ValueError('Supply the original U-MiT_best_val.pth with --checkpoint')
        phase='pilot' if s=='public-pilot' else 'run'
        call('public_train',phase,data,anchors,md,dev,root/'xfer',root/'reference2',a.checkpoint.resolve())
        if phase=='pilot':return call('public_stats','pilot',root)
        return call('public_stats',root,an/'xfer')
    if s=='mix-restore':
        if not a.checkpoint:raise ValueError('Use --checkpoint for the matched source zip')
        return call('matched_restore',a.checkpoint.resolve(),root)
    if s=='mix-input':
        if not a.raw:raise ValueError('Use --raw pointing to the CSF-50K folder with training/images and training/masks.')
        return call('mix_import',data,a.raw.resolve())
    if s in ['mix-pilot','mix-full']:
        call('mix_run','pilot' if s=='mix-pilot' else 'run',data,anchors,md,dev,root/'mix',prior)
        if s=='mix-full':call('mix_stats',root,an/'mix')
        return
    if s=='review-history':return call('review_evidence',data,root,root/'reviews')
    if s=='deep-train-input':
        if not hist.exists():call('fingerprint_rgb','historical',data,hist)
        if not (d/'train_manifest.json').exists():call('deep_input','train',d,hist)
        if not a.commands and not (d/'followup_plan.json').exists():plan(d)
        return call('deep_lock','initial',d)
    if s in ['deep-smoke','deep-fit']:
        phase='smoke' if s=='deep-smoke' else 'full'
        return call('deep_fit',data,anchors,dev,d,d/('smoke' if phase=='smoke' else 'models'),phase)
    if s in ['deep-seal','deep-score']:
        if not a.checkpoint:raise ValueError('Use --checkpoint to specify the released U-MiT parameters')
        w=a.checkpoint.resolve()
        if s=='deep-seal':return call('deep_lock','make',data,d,w)
        return call('deep_eval',d,w)
    if s=='deep-test-input':return call('deep_input','test',d,hist,d/'freeze.json')
    if s=='deep-tables':
        call('deep_lock','check',d/'freeze.json')
        return call('deep_stats',d,an/'D')
    if s=='review-tables':
        call('review_tables',root,an/'review')
        call('review_comparators',root,an/'review')
        call('coverage_evidence',root,an/'footprint')
        call('profile_sampler','run',d,a.workers)
        return call('profile_sampler','summary',d,an/'footprint')
    if s=='field-seal':
        if not (root/'field/deep_id.npz').exists():call('field_plan','refs',root)
        return call('field_plan','lock',root)
    if s=='field-input':
        call('field_plan','fetch',root,min(3,a.workers))
        return call('field_cache',root,root/'test_shards',root/'cif_rgb')
    if s=='field-score':return call('field_score','run',root,min(5,a.workers))
    if s=='field-tables':return call('field_stats',root,an/'E')
    raise ValueError('Unrecognized later stage')
