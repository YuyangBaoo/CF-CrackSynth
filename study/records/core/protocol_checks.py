"""Tools for the proposed plan. No target outcome files are accepted by the
manifest audit. A label-split name is not itself proof of non-use.
"""
import csv,hashlib,itertools,json,math
from pathlib import Path

def fingerprint(path):
    with Path(path).open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def check_roles(rows):
    """Validate opaque ID rows before labels are linked. Use a canonical group_id
    for all views of the same scene, and an unambiguous globally unique sample_id.
    This check is per protocol. The role 'train' can mean source training or
    unlabeled adaptation in the five-domain matrix, always conditional on route.
    """
    seen=set(); owners={};counts={}
    roles={'train','source_validation','test','development_fit','development_proxy',
           'development_validation','held_adapt','held_test','reserved'}
    for r in rows:
        uid,group,digest,role=[r.get(k,'').strip() for k in ('sample_id','group_id','rgb_sha256','role')]
        digest=digest.lower()
        if not uid or not group or role not in roles or uid in seen:raise ValueError('invalid ID or role: '+uid)
        if len(digest)!=64 or set(digest)-set('0123456789abcdef'):raise ValueError('invalid image digest: '+uid)
        seen.add(uid)
        for k,v in [('group',group),('digest',digest)]:
            old=owners.setdefault((k,v),role)
            if old!=role:raise ValueError('cross-role '+k+' in '+uid+' ('+old+', '+role+')')
        counts[role]=counts.get(role,0)+1
    if not seen:raise ValueError('empty manifest')
    return counts

def select_parents(parent_ids,n,salt='CPENG-9187/v1'):
    """Use the exact precommitted parent-key namespace, excluding split labels.
    Pass ALL parents in the designated role before reading any GT or predictions."""
    ids=sorted(set(parent_ids))
    if not ids or any(not isinstance(k,str) or not k.strip() for k in ids):raise ValueError('bad parents')
    if n is None:n=len(ids)
    if not (1<=n<=len(ids)):raise ValueError('sample size')
    return sorted(ids,key=lambda k:(hashlib.sha256((salt+'|'+k).encode()).hexdigest(),k))[:n]

def choose_global(rows,spec):
    """Use only the development source-validation table. An incomplete candidate
    grid or any duplicated seed is an error, never silently dropped."""
    p=spec['global_selection']
    grid=list(itertools.product(p['cap_candidates'],p['fusion_candidates'],p['seeds']))
    got={}
    for r in rows:
        if r['role']!='development_validation':raise ValueError('wrong split')
        k=(int(r['cap']),float(r['rho']),int(r['seed']))
        if k in got or k not in grid:raise ValueError('unexpected key')
        v=float(r['recall_at_fpr_1pct'])
        if not math.isfinite(v) or not 0<=v<=1:raise ValueError('bad metric')
        got[k]=v
    if set(got)!=set(grid):raise ValueError('missing candidate')
    means={(k,r):sum(got[k,r,s] for s in p['seeds'])/len(p['seeds']) for k,r,_ in grid}
    best=max(means.values())
    key=min(k for k,v in means.items() if best-v<=p['tie_epsilon']+1e-12)
    return dict(cap=key[0],rho=key[1],selected_mean=means[key],maximum_mean=best)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('command',choices=['audit-roles','select-global'])
    ap.add_argument('csv_path',type=Path)
    args=ap.parse_args()
    spec=json.loads(Path(__file__).with_name('protocol.json').read_text(encoding='utf-8'))
    with args.csv_path.open('r',encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    result=check_roles(rows) if args.command=='audit-roles' else choose_global(rows,spec)
    print(json.dumps({'result':result,'input_sha256':fingerprint(args.csv_path)},indent=2))
