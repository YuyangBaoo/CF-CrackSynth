"""Offline reconstruction inventory. Reads only retained source training records
and source models. It never deserializes a model by pickle without weights_only.
A private dataset archive is not a public release."""
from pathlib import Path
import csv,json,hashlib
from collections import Counter
from audit_archive import save
import material as m,anchors
def verify(z,out):
    out=Path(out)
    out.mkdir(exist_ok=False,parents=True)
    entries=[]
    net=m.model()
    for s in m.D:
        for b in ['real_only','csf50k_full40k']:
            for i in [0,1,2]:
                ck,meta=m.checkpoint(z,s,b,i)
                net.load_state_dict(ck,strict=True)
                raw=m.read(z,meta['path']+'run_config.json')
                x=json.loads(raw)
                assert x['synthetic_train_records']==(0 if b=='real_only' else 40000)
                assert x['target_manifest']=='' and x['seed']==i
                entries.append(dict(source=s,branch=b,seed=i,key_count=len(ck),input_size=x['image_size'],
                                   epochs=x['epochs'],n_source=x['source_train_records'],source_manifest=x['source_manifest'],
                                   repeat=x['real_repeat'],synthetic_train=x['synthetic_train_records'],aug=x['augment'],
                                   relpath=meta['path']+'best.pt',file_sha256=meta['sha256'],state_sha256=anchors.state_hash(ck),
                                   config_sha256=hashlib.sha256(raw).hexdigest()))
    save(out,'source_inventory.csv',entries)
    sets=[]
    for d in m.D+['tut_crack','csf50k_full']:
        re=m.records(z,d)
        train=[r for r in re if r['split']=='train']
        for r in train:
            for k in ['image','label']:assert z.getinfo(m.P+r[k]).file_size>0
        sets.append(dict(dataset=d,n=len(re),training_files_paired=len(train),
                         manifest_sha256=hashlib.sha256(m.read(z,'database/canonical/manifests/'+d+'.jsonl')).hexdigest()))
    save(out,'manifest_inventory.csv',sets)
    return len(entries),sets
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('archive');p.add_argument('out',type=Path)
    a=p.parse_args()
    f,z=m.open_archive(a.archive)
    with f,z:print(verify(z,a.out))
