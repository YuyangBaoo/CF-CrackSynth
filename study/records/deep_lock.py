"""Later replication analysis lock. Fits, source calibrations, existing reference,
scoring scripts and the deterministic two-list decision are committed together.
Does not need torch for local pre-download validation. No test arrays opened."""
from pathlib import Path
import sys,hashlib,datetime,json
BASE=Path(__file__).resolve().parent
for core in (BASE/'core',BASE/'studyA/core'):
    if core.is_dir():sys.path.insert(0,str(core));break
import seal3
from protocol_checks import fingerprint as sha
from seal3 import save,read,now
T='deepcrack';BRANCHES=('A','B')
CODE=('deep_input.py','deep_fit.py','deep_lock.py','deep_eval.py','deep_stats.py','review_choice.py',
      'review_evidence.py','review_tables.py','aggregate.py','review_comparators.py',
      'coverage_choice.py','coverage_evidence.py','profile_sampler.py')
def paths():
    files={k:BASE/k for k in CODE}
    files['footprint_plan.json']=BASE/('footprint_plan.json' if (BASE/'footprint_plan.json').exists() else 'record/footprint_plan.json')
    files['reference_umit.py']=BASE/('deep_umit.py' if (BASE/'deep_umit.py').exists() else 'reference_umit.py')
    files['umit_calibration.json']=BASE/('umit_calibration.json' if (BASE/'umit_calibration.json').exists() else 'reference2/calibration.json')
    return files
def check_inputs(root):
    plan=read(root/'followup_plan.json')
    assert plan['id']=='CPENG-9187/Liu-replication-1'
    assert plan['original_seal']==sha(BASE/'freeze.json')
    prev=read(BASE/'freeze.json')
    assert seal3.inv()==prev['scripts']
    scripts={k:sha(p) for k,p in paths().items()}
    for name,h in read(paths()['footprint_plan.json'])['scripts'].items():assert scripts[name]==h
    inp={**scripts,'deep/train_manifest.json':sha(root/'train_manifest.json')}
    for k,v in plan['inputs'].items():assert inp[k]==v,(k,v,inp[k])
    ref=read(paths()['umit_calibration.json'])
    assert ref['script']==scripts['reference_umit.py'] and ref['n_val']==5000 and ref['threshold']==.9 and ref['normalization']=='unit'
    return plan,prev,scripts,ref
def code(b,s,a,k):return f'{b}/{s}_to_{T}/{a}/{k}'
def methods():
    cfg=seal3.cfg()
    return cfg['cif']['panel_arms'][:8]+cfg['historical']['analytic']
def order():
    return [code(b,s,a,k) for b in BRANCHES for s in seal3.D for k in range(3) for a in methods()]
def validate(frozen,review=True,models=None):
    if not __debug__:raise RuntimeError('assertions required')
    frozen=Path(frozen);d=read(frozen);root=frozen.parent
    assert d['stage']=='post_CiF_frozen_before_Liu_test_retrieval' and d['training']==sha(root/'train_manifest.json')
    plan,prev,scripts,ref=check_inputs(root)
    assert d['plan']==sha(root/'followup_plan.json') and d['scripts']==scripts
    assert d['core']==seal3.inv() and d['selection']==prev['selection']
    assert d['reference']==ref and d['contrasts']==plan['primary_contrasts']
    assert len(d['models'])==600 and set(d['models'])==set(order())
    if review:
        assert d['review']==plan['review'] and all(k in d['scripts'] for k in ['review_choice.py','review_evidence.py','review_tables.py'])
    seen=set()
    for uid,r in d['models'].items():
        assert uid==code(r['branch'],r['source'],r['arm'],r['seed'])
        assert r['model'] in d['weights'] and .10<=r['cal']['threshold']<=.90
        assert r['cal']['threshold']==float(max(r['cal']['curve'],key=lambda k:(r['cal']['curve'][k],-float(k))))
        if models is not None and r['record'] not in seen:
            seen.add(r['record']);assert sha(models/r['record'])==r['record_hash']
    if models is not None:
        for key,h in d['weights'].items():assert sha(models/'weights'/(key+'.pt'))==h
        for f,h in d['metadata'].items():assert sha(models/f)==h
    return d
def make(archive,root,weights):
    import material as m,trainlab as tl,anchors,scorelab as ev,scenes
    import torch
    started=now()
    out=root/'freeze.json';models=root/'models'
    for path in ('DeepCrack.zip','test_grid.npz','input_started.json','test_manifest.json','freeze.json'):
        assert not (root/path).exists()
    plan,prev,scripts,ref=check_inputs(root)
    assert sha(weights)==ref['weights']
    train=read(root/'train_manifest.json')
    assert train['rgb']==sha(root/'train_rgb.npz')
    assert read(root/'smoke/checked.json')['code']==scripts['deep_fit.py']
    assert read(root/'smoke/checked.json')['train']==train['rgb']
    assert len(train['selected'])==288 and train['test_metadata_count']==237 and train['test_families']==60
    assert tl.PANEL+list(tl.ob.CONTROLS)==methods() and len(methods())==20
    assert m.D==seal3.D
    ids=scenes.ids_digest(train['selected']);rows={};states={};meta={}
    f,z=m.open_archive(archive)
    with f,z:
        for s in seal3.D:
            sv=ev.calibration(z,s)
            for b in BRANCHES:
                path=tl.route(models,b,s,T);ready=read(path/'complete.json')
                assert ready['seeds']==[0,1,2] and ready['arms']==tl.PANEL and ready['analytic']==list(tl.ob.CONTROLS)
                for g in sorted(path.glob('*.json')):meta[g.relative_to(models).as_posix()]=sha(g)
                reg=read(path/'design.json')
                assert reg['branch']==b and reg['source']==s and reg['target']==T and reg['target_ids']==ids
                assert reg['selection']==prev['selection'] and bool(reg['replay_csf'])==(b=='B')
                assert len(read(path/'probe_bank.json'))==64
                for k in range(3):
                    anchors.setup(k)
                    initial=read(path/'anchor'/(str(k)+'.json'))['model']
                    if b=='A':assert initial==prev['models'][f'A/{s}_to_cif/anchor/{k}']['model']
                    for keys in [[v] for v in ready['arms']]+[ready['analytic']]:
                        name=keys[0]
                        rec=path/('observer' if name in ready['analytic'] else name)/(str(k)+'.json')
                        net,md=ev.get_net(models,path,ready,name,k)
                        assert md['regime']==reg and md['seed']==k and md.get('anchor',initial)==initial
                        sig=md['model']
                        if name in ready['analytic']:assert sig==initial
                        if sig not in states:states[sig]=sha(models/'weights'/(sig+'.pt'))
                        table=ev.cal_all(net,md.get('estimate'),keys,sv)
                        for arm in keys:
                            failed=md.get('failure')
                            if arm in ready['analytic'] and md['estimate']['heads'][arm].get('fallback'):failed='readout fallback'
                            rows[code(b,s,arm,k)]=dict(source=s,arm=arm,seed=k,branch=b,model=sig,
                                 cal=table[arm],record=rec.relative_to(models).as_posix(),record_hash=sha(rec),failure=failed)
                        del net
                    print('sealed',b,s,k,len(rows),flush=True)
                torch.cuda.empty_cache()
    assert set(rows)==set(order())
    data=dict(stage='post_CiF_frozen_before_Liu_test_retrieval',started=started,utc=now(),selection=prev['selection'],
              scripts=scripts,core=seal3.inv(),environment=seal3.status(),plan=sha(root/'followup_plan.json'),
              contrasts=plan['primary_contrasts'],review=plan['review'],training=sha(root/'train_manifest.json'),
              smoke=sha(root/'smoke/checked.json'),reference=ref,weights=states,metadata=meta,models=rows)
    save(out,data);validate(out,models=models)
    print('checked',len(rows),len(states),sha(out),flush=True)
if __name__=='__main__':
    if not __debug__:raise ValueError('enable assertions')
    if sys.argv[1]=='make':make(*map(Path,sys.argv[2:]))
    elif sys.argv[1]=='check':print(len(validate(Path(sys.argv[2]))['models']))
    elif sys.argv[1]=='initial':print(sorted(check_inputs(Path(sys.argv[2]))[2]))
    else:raise ValueError('unknown operation')
