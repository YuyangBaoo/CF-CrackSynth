"""No network, external packages, weights or images needed. Run with Python 3.11+."""
import csv,sys,hashlib,json,itertools,math,statistics,collections
from pathlib import Path
B=Path(__file__).resolve().parent
ROOT=B/'records'
sys.path.insert(0,str(ROOT/'core'))
from protocol_checks import choose_global
def rows(k):
    with open(ROOT/k,encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def read(k):return json.loads((ROOT/k).read_text(encoding='utf8'))
def near(x,y):assert math.isclose(float(x),float(y),rel_tol=2.e-11,abs_tol=1.e-12),(x,y)
names=('anchor','H','v6_unlinked','v6')
def run():
    if not __debug__:raise ValueError('Leave assertions enabled')
    files=set()
    for line in (B/'FILES.sha256').read_text(encoding='utf8').splitlines():
        h,f=line.split('  ',1)
        p=(B/f).resolve()
        assert p.is_relative_to(B) and f not in files
        assert hashlib.sha256(p.read_bytes()).hexdigest()==h,f
        files.add(f)
    print('Verified',len(files),'snapshot files.')
    data=rows('dev/grid.csv')
    rule=dict(global_selection=dict(cap_candidates=[64,128,256],fusion_candidates=[0,.25,.5,.75,1],seeds=[0,1,2],tie_epsilon=.001))
    pick=choose_global(data,rule)
    assert pick==read('dev/selection.json')and len(data)==45
    print('Development cap and final weight',pick['cap'],pick['rho'])
    p=rows('s2ds_743.csv');d=rows('s2ds_difference_44.csv')
    assert len(p)==743 and len(d)==44 and len({r['id'] for r in p})==743
    assert {r['id'] for r in d}=={r['id']for r in p if r['all232']!=r['paper188']}
    assert sum(int(r['all232'])for r in p)==232 and sum(int(r['paper188'])for r in p)==188
    assert all((int(r['canonical_pixels'])>0)==bool(int(r['all232']))for r in p)
    print('S2DS',len(p),'rows, 232 crack positive, 44 restored')
    pairs=rows('pair_records/recipes.csv')
    counts=collections.Counter(d['bank'] for d in pairs)
    assert len(counts)==100 and set(counts.values())=={64}
    assert len({(r['bank'],r['number'])for r in pairs})==len(pairs)
    print(len(pairs),'recipes across',len(counts),'banks')
    sources={'cracktree260','crack500','crackls315','cfd','s2ds_crack'}
    print('Means in percent. The last two columns are differences in percentage points.')
    print(f"{'Series':<10} {'Start':>8} {'Hard':>8} {'Insert':>8} {'Paired':>8} {'P-H':>8} {'P-I':>8}")
    for series,filters in [('A',{}),('B',{}),('mix',{'comb':'AA'}),('mix',{'comb':'MM'}),('xfer',{}),('C',{}),('D',{'branch':'A'})]:
        label=series if series!='mix' else 'mix-'+filters['comb']
        def load(table):return [d for d in rows('analysis/'+series+'/'+table+'.csv')if all(d[k]==v for k,v in filters.items())]
        agg=load('macro')
        models=load('model')
        metrics=['r1','p1','ap']
        if series in ('A','B'):metrics+=['r05','r2','fpr','cldice','bf1','dice','queue_r5','queue_r6']
        res={}
        for method in set(names)|({'probe','probe_H','ridge'} if series=='C' else set()):
            [m]=[k for k in agg if k['arm']==method]
            arms=[k for k in models if k['arm']==method]
            pairs={(s,t)for s in sources for t in (['cif'] if series=='C' else ['deepcrack'] if series=='D' else sources) if s!=t}
            assert {(k['source'],k['target'])for k in arms}==pairs and len(arms)==len(pairs)*3
            grouped={}
            for s,t in pairs:
                a=[k for k in arms if (k['source'],k['target'])==(s,t)]
                assert sorted(int(x['seed']) for x in a)==[0,1,2],(series,method,s,t)
                grouped[s,t]={k:statistics.fmean(float(x[k])for x in a) for k in metrics}
            for k in metrics:near(statistics.fmean(x[k]for x in grouped.values()),m[k])
            res[method]=float(m['r1'])
        print(f"{label:<10}",' '.join(f'{100*res[k]:8.3f}' for k in names),*(f"{100*(res['v6']-res[k]):+8.3f}" for k in names[1:3]))
        if series=='C':
            verdict=read('analysis/C/decision.json')
            decisions=rows('analysis/C/decision.csv')
            assert len(decisions)==5
            for r in decisions:
                near(res[r['first']]-res[r['second']],r['estimate'])
                assert int(r['pass99'])==int(float(r['lo99'])>0)
            assert verdict=={a:all(int(r['pass99']) for r in decisions if r['first']==a) for a in ['v6','probe']}
            print('First CiF decisions',verdict)
    region=rows('analysis/exact/record.csv')
    matched=collections.defaultdict(list)
    for r in region:
        k=tuple(r[x] for x in ('branch','set','cap','source','target','seed'))
        matched[k].append(r)
        near(int(r['tp'])/int(r['g']),r['recall'])
        near(int(r['fp'])/int(r['n']),r['actual'])
        assert 0<=int(r['fp'])<=int(r['cap'])*int(r['n'])
    for k,a in matched.items():
        assert len(a)>1 and len({(r['fp'],r['n'],r['g']) for r in a})==1,k
    for r in rows('analysis/exact/macro.csv'):
        a=[x for x in region if all(r[k]==x[k]for k in ('branch','set','cap','arm'))]
        assert len(a)==int(r['n'])==60
        near(statistics.fmean(float(x['recall'])for x in a),r['recall'])
        near(statistics.fmean(float(x['actual'])for x in a),r['mean_fp'])
    print('Identical false counts in',len(matched),'comparisons across',len(region),'records.')
    print('All checks passed. Estimates are conditional on the recorded experiments.')
if __name__=='__main__':run()
