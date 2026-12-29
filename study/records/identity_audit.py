"""Secondary provenance check of all test records vs the 380 actual input photos.
RGB identity, file identity and equal numeric IDs are separate tests.
No annotation or score is read. This does not change any exclusion decision.
"""
from pathlib import Path
import sys,collections
import aggregate as ag
def run(base,out):
    tr=base/'cif_train_meta.json'
    if not tr.exists():tr=base/'cif_rgb2/rgb.json'
    if not tr.exists():tr=base/'cif_rgb/rgb.json'
    train=ag.read(tr);main=ag.read(base/'panelcache/identity.json')['rows'];lab=ag.read(base/'field/identity.json')
    assert ag.sha(tr)==ag.read(base/'freeze.json')['rgb_hash']
    assert lab['plan']==ag.sha(base/'field/plan.json')
    later=lab['rows']
    assert len(main)==480 and len(train)==380 and len(later)>0
    test=main+later;assert len({r['uid'] for r in test})==len(test)
    prior=[('train',row) for row in train];audit=[];events=[]
    for tag,block in [('C',main),('E',later)]:
        groups=collections.Counter()
        for r in block:
            hits=[]
            for stage,v in prior:
                file=(v['file_sha256']==r['file_sha256'])
                rgb=(v['pixel_sha256']==r['pixel_sha256'])
                name=(v['uid']==r['uid'])
                if not (file or rgb or name):continue
                dim=int((v['height'],v['width'])==(r['height'],r['width']))
                event=dict(study=tag,uid=r['uid'],shard=r['shard'],previous=stage,other=v['uid'],
                           id_match=int(name),file_match=int(file),rgb_match=int(rgb),same_shape=dim,
                           excluded=int(bool(r['exclude'])))
                assert r['exclude']
                hits.append(event)
            events+=hits
            for stage in ['train','C','E']:
                subset=[a for a in hits if a['previous']==stage]
                for flag in ['id_match','file_match','rgb_match']:
                    groups[stage+'_'+flag]+=int(any(a[flag] for a in subset))
            groups['id_only']+=int(bool(hits) and all(a['id_match'] and not a['file_match'] and not a['rgb_match'] for a in hits))
            groups['other_excluded']+=int(bool(r['exclude']) and not hits)
            groups['excluded']+=int(bool(r['exclude']))
            prior.append((tag,r))
        audit.append(dict(study=tag,n=len(block),**groups))
    assert len(events)==54 and sum(a['excluded'] for a in audit)==54
    assert sum(r['file_match']!=r['rgb_match'] for r in events)==0
    assert sum(r['same_shape'] and r['id_match'] for r in events)==0
    ag.write(out/'checks.csv',audit);ag.write(out/'events.csv',events)
    print(len(test),'test identities vs',len(train),'training records.',len(events),'matches.')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
