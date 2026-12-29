"""Train grouped anchors and export controlled models. No evaluation labels
or benchmark scores are read by the fit/adapt commands. A uses grouped real
data throughout. B is a conditional comparison using historical CSF anchors.
The 'preflight' task loads legacy real-only teachers for resource checks only.
"""
import csv,hashlib,json,time,sys,itertools
from pathlib import Path
import numpy as np
import torch
import anchors, material as m, folds, scenes, intervention as it
from protocol_checks import fingerprint,choose_global
from audit_archive import save
import develop

D=m.D
SEEDS=[0,1,2]
PRIMARY=['anchor','H','H_edge','native_H','v6_unlinked','v6','st']
COMMON=PRIMARY+['replay','random_v6']
FULL=COMMON+['v6_no_zero','random_H','native_random_H','native_random_plain_negative']
def readlock(folder):
    folder=Path(folder)
    select=json.loads((folder/'selection.json').read_text(encoding='utf8'))
    with (folder/'grid.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    assert select==choose_global(rows,develop.RULE)
    return dict(**select,grid_hash=fingerprint(folder/'grid.csv'))

def getrows(z,domain,split):
    if split not in ('train','val','test') or domain not in D:raise ValueError('role')
    approved={a['uid'] for a in folds.build(z) if a['dataset']==domain and a['role']==split}
    seq=[a for a in m.records(z,domain) if a['sample_id'] in approved]
    assert len(seq)==len(approved) and all(a['split']==split for a in seq)
    return sorted(seq,key=lambda r:r['sample_id'])
def samples(z,domain,split='train',labeled=False):
    rows=getrows(z,domain,split)
    return [r['sample_id'] for r in rows],m.arr(z,rows,need_mask=labeled)
def cache_cif(path):
    folder=Path(path)
    meta=json.loads((folder/'rgb.json').read_text(encoding='utf8'))
    import cif_full
    expected={Path(x['path']).stem for x in cif_full.fixed()['train_full']}
    if set(x['shard'] for x in meta)!=expected:raise ValueError('incomplete or unexpected training panel')
    meta.sort(key=lambda k:k['uid'])
    arrays=[]
    for a in meta:
        if a['rgb']!=m.sid(a['uid'])+'.npy':raise ValueError('RGB filename')
        f=folder/a['rgb']
        assert fingerprint(f)==a['rgb_hash']
        arrays.append(np.load(f,allow_pickle=False))
    return [r['uid'] for r in meta],np.stack(arrays)
def anchors_for(z,source,branch,folder=None):
    if branch not in ('A','B','preflight'):raise ValueError('branch')
    if branch!='A':
        return {s:m.checkpoint(z,source,'real_only' if branch=='preflight' else 'csf50k_full40k',s)[0] for s in SEEDS}
    models={}
    for seed in SEEDS:
        root=Path(folder)/source/str(seed)
        meta=json.loads((root/'anchor.json').read_text(encoding='utf8'))
        assert meta['source']==source and meta['seed']==seed and meta['epochs']==120
        assert meta['fit_digest']==scenes.ids_digest([r['sample_id'] for r in getrows(z,source,'train')])
        ck=torch.load(root/'anchor.pt',map_location='cpu',weights_only=True)
        assert anchors.state_hash(ck)==meta['sha256']
        models[seed]=ck
    return models
def fit(z,folder,source):
    ids,(x,y)=samples(z,source,labeled=True)
    for seed in SEEDS:
        dest=Path(folder)/source/str(seed)
        if (dest/'anchor.json').exists():
            prev=json.loads((dest/'anchor.json').read_text(encoding='utf8'))
            assert prev['fit_digest']==scenes.ids_digest(ids) and prev['seed']==seed
            assert anchors.state_hash(torch.load(dest/'anchor.pt',weights_only=True,map_location='cpu'))==prev['sha256']
            continue
        dest.mkdir(parents=True,exist_ok=False)
        state,meta=anchors.train(x,y,seed)
        meta.update(source=source,fit_digest=scenes.ids_digest(ids))
        torch.save(state,dest/'anchor.pt')
        (dest/'anchor.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
        print('finished anchor',source,seed,flush=True)
def replay_source(z,data,branch,k):
    if branch=='A':return data,[]
    assert branch=='B'
    syn=[r for r in m.records(z,'csf50k_full') if r['split']=='train']
    assert len(syn)==40000
    syn=sorted(syn,key=lambda r:m.sid('9187-csf-replay|'+r['sample_id']))[:k]
    new=m.arr(z,syn,need_mask=True)
    # Shuffle and cycle the union; the effective mix follows pool sizes.
    return tuple(np.concatenate([a,b]) for a,b in zip(data,new)),[r['sample_id'] for r in syn]
def run(z,root,source,target,branch,devdir,anchors_dir,cif_folder=None,*,progress=None):
    if source==target or source not in D or target not in D+['cif']:raise ValueError('off diagonal only')
    if target=='cif' and branch!='A':raise ValueError('CiF is CSF-free')
    locked=readlock(devdir)
    K,rho=locked['cap'],locked['rho']
    out=Path(root)/branch/(source+'_to_'+target)
    out.mkdir(parents=True,exist_ok=False)
    ids,data=samples(z,source,labeled=True)
    targetids,xx=cache_cif(cif_folder) if target=='cif' else samples(z,target)
    if set(ids)&set(targetids):raise ValueError('cross-role IDs')
    models=anchors_for(z,source,branch,anchors_dir)
    replay,extra=replay_source(z,data,branch,K)
    arms=PRIMARY if target=='cif' else (FULL if branch=='A' else COMMON)
    for native,random in itertools.product([False,True],[False,True]):
        these=[a for a in arms if a.startswith('native_')==native and a.removeprefix('native_').startswith('random_')==random]
        if not these:continue
        if native:bank,log=scenes.native_negative(xx,targetids,models,K,random_order=random)
        else:
            bank,log=scenes.bank(xx,targetids,data[1],ids,models,K=K,random_order=random)
            log['summary']=scenes.summary(bank,log,K)
        tag=('native_' if native else '')+('random' if random else 'rank')
        (out/(tag+'.json')).write_text(json.dumps(log),encoding='utf8')
        for seed,start in models.items():
            for arm in these:
                armname=arm.removeprefix('native_').removeprefix('random_')
                if armname=='anchor':
                    final=start
                    info=dict(arm='anchor',updates=0,seconds=0.)
                else:
                    trained,info=it.adapt(start,replay,bank,seed,armname,progress=progress)
                    final=it.fused(start,trained,rho)
                folder=out/arm/str(seed)
                folder.mkdir(parents=True,exist_ok=False)
                # Retain the separately prespecified full-update diagnostic if rho=0.
                if rho==0 and armname!='anchor':torch.save(trained,folder/'full_update_only.pt')
                torch.save(final,folder/'model.pt')
                desc=dict(source=source,target=target,branch=branch,arm=arm,seed=seed,
                          selection=locked,anchor=anchors.state_hash(start),model=anchors.state_hash(final),
                          bank=log['digest'],source_list=scenes.ids_digest(ids),replay_csf=extra,training=info)
                (folder/'protocol.json').write_text(json.dumps(desc),encoding='utf8')
                print(branch,source,target,arm,seed,flush=True)
    (out/'complete.json').write_text(json.dumps(dict(arms=arms,seeds=SEEDS,lock=locked)),encoding='utf8')

def preflight(z,out,maxcap=256,progress=None):
    # No target segmentation labels, no model updates, no test outcomes.
    out=Path(out); out.mkdir(parents=True,exist_ok=False)
    cache={d:samples(z,d) for d in D}
    rows=[]
    for s in D:
        ids,(x,y)=samples(z,s,labeled=True)
        models=anchors_for(z,s,'preflight')
        for t in D:
            if s==t:continue
            tids,xx=cache[t]
            start=time.monotonic()
            try:
                pool,log=scenes.bank(xx,tids,y,ids,models,K=maxcap)
            except RuntimeError as err:
                if not str(err).startswith(('no eligible image','QC bank incomplete')):raise
                (out/(s+'_to_'+t+'.failure.txt')).write_text(str(err))
                if progress is not None:progress.update(source=s,target=t,failed=str(err)[:100])
                continue
            for k in sorted({64,128,maxcap}):
                if k<=maxcap:rows.append(dict(source=s,target=t,**scenes.summary(pool,log,k),screened_total=sum('radius' in r for r in log['ranks']),seconds_full=round(time.monotonic()-start,3)))
            del pool,log
            if progress is not None:progress.update(source=s,target=t,rows=len(rows))
    save(out,'feasibility.csv',rows)
    return rows
def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['fit','adapt','preflight'])
    p.add_argument('archive');p.add_argument('out',type=Path)
    p.add_argument('--source',choices=D+['all'],default='all')
    p.add_argument('--target',choices=D+['all','cif'],default='all')
    p.add_argument('--branch',choices=['A','B'],default='A')
    p.add_argument('--anchors',type=Path);p.add_argument('--dev',type=Path)
    p.add_argument('--cif-cache',type=Path)
    p.add_argument('--full',action='store_true',help='explicitly run the multi-seed phase, after the single-seed decision')
    a=p.parse_args()
    if a.task!='preflight' and not a.full:p.error('multi-seed phase disabled by default; first use bridge.py for the single seed')
    if a.task=='adapt' and (not a.dev or (a.branch=='A' and not a.anchors)):p.error('supply --dev and A --anchors')
    if a.task=='adapt' and a.target=='cif' and not a.cif_cache:p.error('supply --cif-cache')
    if a.task=='adapt' and a.source==a.target and a.source!='all':p.error('source and target coincide')
    anchors.setup(0)
    f,z=m.open_archive(a.archive)
    with f,z:
        if a.task=='preflight':return preflight(z,a.out)
        for s in (D if a.source=='all' else [a.source]):
            if a.task=='fit':fit(z,a.out,s);continue
            for t in (D if a.target=='all' else [a.target]):
                if s==t:continue
                dest=a.out/a.branch/(s+'_to_'+t)
                if (dest/'complete.json').exists():
                    assert json.loads((dest/'complete.json').read_text())['lock']==readlock(a.dev)
                    continue
                run(z,a.out,s,t,a.branch,a.dev,a.anchors,a.cif_cache)
if __name__=='__main__':main()
