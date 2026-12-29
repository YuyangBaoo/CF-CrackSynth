"""Apply the prospective feasibility rule to retrospective validation only."""
from pathlib import Path
import json,csv,hashlib,sys,statistics as st
D=['cracktree260','crack500','crackls315','cfd','s2ds_crack']
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def assess(folder,out):
    folder=Path(folder);out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    rule=Path(__file__).with_name('eligibility.json')
    old={tuple(r) for r in json.loads(rule.read_text())['development_exposed']}
    rows=[];obs=[];hashes={}
    for s in D:
        for t in D:
            if s==t:continue
            path=folder/f'{s}_to_{t}.json'
            m=json.loads(path.read_text());hashes[path.name]=digest(path)
            assert m['source']==s and m['target']==t and m['role']=='retained_validation' and m['seed']==0
            res=m['results'];q=m['observer']
            for name,rec in res.items():
                a=rec['budgets']['0.01'];o=rec['operating']
                rows.append(dict(source=s,target=t,seed=0,exposed=int((s,t) in old),arm=name,r=a['recall'],
                    p=a['precision'],ap=rec['ap'],dice=o['dice_macro'],fpr=o['fpr'],threshold=o['threshold'],
                    t=q['index'],perm=q['permutation_error'],vratio=q['reliability']['variance_ratio'],
                    coefficient_norm=sum(q['heads']['probe']['w'][9:]),failed=q['heads']['probe']['fallback']))
            if (s,t) not in old:
                def delta(key,control='anchor'):
                    def get(a):return res[a]['ap'] if key=='ap' else res[a]['budgets']['0.01']['recall']
                    return get('probe')-get(control)
                obs.append(dict(s=s,t=t,r=delta('r'),ap=delta('ap'),ridge=delta('r','ridge')))
    assert len(obs)==18 and len(hashes)==20
    with (out/'gate.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    by={t:st.mean(x['r'] for x in obs if x['t']==t) for t in D}
    x=dict(mean_recall=st.mean(a['r'] for a in obs),wins=sum(a['r']>0 for a in obs),median_ap=st.median(a['ap'] for a in obs),
           leave500=st.mean(a['r'] for a in obs if a['t']!='crack500'),targets=by,
           mean_vs_ridge=st.mean(a['ridge'] for a in obs),wins_vs_ridge=sum(a['ridge']>0 for a in obs),
           fail=any(a['failed'] for a in rows),max_error=max(a['perm'] for a in rows))
    x['pass']=not x['fail'] and x['mean_recall']>.02 and x['wins']>=10 and x['median_ap']>=0 and x['leave500']>=0 and sum(v>0 for v in by.values())>=2
    print(json.dumps(x,indent=2))
    x['signatures']=hashes;x['rule']=digest(rule)
    (out/'gate.json').write_text(json.dumps(x,indent=2,allow_nan=False))
    return x
if __name__=='__main__':assess(*sys.argv[1:3])
