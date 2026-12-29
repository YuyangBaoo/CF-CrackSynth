"""Before fetching any test shard: create a self-consistency record for all
models, calibration thresholds, the source lock and scoring code. Local
checksums alone are not an independent timestamp, permission, or proof of blinding.
"""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,sys
from protocol_checks import fingerprint
import cif_full
HERE=Path(__file__).resolve().parent
DOMAINS=['cracktree260','crack500','crackls315','cfd','s2ds_crack']
ARMS=['anchor','H','H_edge','native_H','v6_unlinked','v6','st']
def inventory():
    files=[*HERE.glob('*.py'),HERE/'cif_manifest_source.json',HERE/'panel.json',HERE/'protocol.json']
    return {p.name:fingerprint(p) for p in sorted(files)}
def expected():
    return sorted('A/'+s+'_to_cif/'+a+'/'+str(seed) for s in DOMAINS for a in ARMS for seed in range(3))
def freeze(archive,weights,devdir,cif_cache,dest):
    import torch,material as m,matrix,anchors,evaluate
    assert DOMAINS==m.D and ARMS==matrix.PRIMARY
    protocol=json.loads((HERE/'protocol.json').read_text(encoding='utf8'))
    lock=matrix.readlock(devdir)
    assert lock['cap']==protocol['selected']['cap'] and lock['rho']==protocol['selected']['rho']
    if dest.exists():raise FileExistsError(dest)
    weights=Path(weights).resolve()
    cif_folder=Path(cif_cache).resolve()
    ids,imgs=matrix.cache_cif(cif_folder)
    del imgs
    if len(set(ids))!=len(ids):raise ValueError('duplicate IDs')
    result={}
    f,z=m.open_archive(archive)
    seen={}
    with f,z:
        for rel in expected():
            key=weights/rel
            x=json.loads((key/'protocol.json').read_text())
            assert x['selection']==lock and x['target']=='cif' and x['branch']=='A' and not x['replay_csf']
            assert rel=='A/'+x['source']+'_to_cif/'+x['arm']+'/'+str(x['seed'])
            ck=torch.load(key/'model.pt',map_location='cpu',weights_only=True)
            assert anchors.state_hash(ck)==x['model']
            k=x['source'],x['seed']
            seen.setdefault(k,x['anchor'])
            assert x['anchor']==seen[k]
            if x['arm']=='anchor':assert x['model']==x['anchor']
            if x['arm'] in ('v6_unlinked','H','v6','H_edge'):
                b=k+('bank',)
                seen.setdefault(b,x['bank'])
                assert x['bank']==seen[b]
            cal=evaluate.calibrate(z,x,ck)
            result[rel]=dict(sha256=fingerprint(key/'model.pt'),protocol_sha=fingerprint(key/'protocol.json'),calibration=cal)
    obj=dict(stage='prospective_pretest',utc=datetime.now(timezone.utc).isoformat(),lock=lock,
             scripts=inventory(),models=result,train_ids=sorted(ids),cache_hash=fingerprint(cif_folder/'rgb.json'))
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('x',encoding='utf8') as u:json.dump(obj,u,sort_keys=True,indent=2)
    print('Archive this before fetching test data:',fingerprint(dest))
def validate(path,weights=None):
    f=json.loads(Path(path).read_text(encoding='utf8'))
    if f['stage']!='prospective_pretest' or f['scripts']!=inventory():raise ValueError('protocol or script mismatch')
    if sorted(f['models'])!=expected() or not f['train_ids']:raise ValueError('incomplete model inventory')
    for k,v in f['models'].items():
        if len(v['sha256'])!=64 or not .1<=v['calibration']['threshold']<=.9:raise ValueError('invalid seal')
        if weights:
            root=Path(weights)/k
            if fingerprint(root/'model.pt')!=v['sha256'] or fingerprint(root/'protocol.json')!=v['protocol_sha']:
                raise ValueError('changed model '+k)
    return f
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('archive');p.add_argument('weights',type=Path);p.add_argument('devdir',type=Path)
    p.add_argument('cif_cache',type=Path);p.add_argument('dest',type=Path)
    a=p.parse_args()
    freeze(a.archive,a.weights,a.devdir,a.cif_cache,a.dest)
