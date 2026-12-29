"""Fail closed if an expected retrospective run is absent or has a different
lock. Keep 60 differences separate; a model seed is not a new study site.
This script requires final all-arm runs including region metrics on PRIMARY.
"""
import json,statistics,itertools
from pathlib import Path
import matrix
from audit_archive import save

def reduce(root,out):
    out.mkdir(parents=True,exist_ok=False)
    rows=[]; lock=None
    for branch,arms in [('A',matrix.FULL),('B',matrix.COMMON)]:
        for s,t in itertools.permutations(matrix.D,2):
            for seed in range(3):
                achk=None;bank=None
                for method in arms:
                    src=root/branch/(s+'_to_'+t)/method/str(seed)/'scores.json'
                    r=json.loads(src.read_text());meta=r['protocol']
                    assert (branch,s,t,seed,method)==tuple(meta[k] for k in ('branch','source','target','seed','arm'))
                    if lock is None:lock=meta['selection']
                    if achk is None:achk=meta['anchor']
                    assert lock==meta['selection'] and achk==meta['anchor']
                    if not method.startswith(('native_','random_')):
                        if bank is None:bank=meta['bank']
                        assert bank==meta['bank']
                    roc=r['budgets']['0.01'];op=r['deployment'];imgs=r['images']
                    rec=dict(branch=branch,source=s,target=t,seed=seed,method=method,
                             precision1=roc['precision'],recall1=roc['recall'],ap=roc['ap'],
                             feasible_fpr=roc['achieved_fpr'],recall_half=r['budgets']['0.005']['recall'],
                             recall_two=r['budgets']['0.02']['recall'],deploy_threshold=r['calibration']['threshold'],
                             deploy_recall=op['recall'],deploy_precision=op['precision'],deploy_fpr=op['fpr'],
                             dice=imgs['dice'],positive_dice=imgs['all_positive_dice'],bf1=imgs['bf1'],
                             cldice=imgs['cldice'],negative_trigger_rate=imgs['negative_trigger_rate'])
                    for budget in [5,6]:
                        for protocol in ['queue','legacy']:
                            val=actual=covered=None
                            if method in matrix.PRIMARY:
                                if protocol=='queue':
                                    a=r['regions']['fixed_queue'][budget-1]
                                    covered=a['covered'];val=a['recall'];actual=a['achieved_fppi']
                                else:
                                    a=r['regions']['legacy_budget'][budget-1]
                                    covered=a['covered']
                                    if a['point'] is not None:val=a['point']['recall'];actual=a['point']['fppi']
                            pref=protocol+'_'+str(budget)
                            rec[pref+'_covered']=covered
                            rec[pref+'_recall']=val if covered else None
                            rec[pref+'_actual']=actual
                    rows.append(rec)
    save(out,'runs.csv',rows)
    index={(r['branch'],r['source'],r['target'],r['seed'],r['method']):r for r in rows}
    wanted=[('v6','H'),('v6','native_H'),('v6','H_edge'),('v6','st'),('v6','anchor'),
            ('v6','replay'),('v6','v6_unlinked'),('v6','random_v6'),('v6','v6_no_zero'),
            ('native_random_H','native_random_plain_negative'),('H','random_H')]
    metrics=[k for k in rows[0] if k not in ['branch','source','target','seed','method'] and not k.endswith('_covered')]
    ds=[];by=[]
    for br,(a,b) in itertools.product(['A','B'],wanted):
        if br=='B' and (a not in matrix.COMMON or b not in matrix.COMMON):continue
        tmp=[]
        for s,t in itertools.permutations(matrix.D,2):
            for seed in range(3):
                p,q=[index[br,s,t,seed,k] for k in [a,b]]
                diff=dict(branch=br,source=s,target=t,seed=seed,arm=a,control=b)
                diff.update({k:p[k]-q[k] if p[k] is not None and q[k] is not None else None for k in metrics})
                ds.append(diff);tmp.append(diff)
        for group in ['all']+['only_'+t for t in matrix.D]+['exclude_'+t for t in matrix.D]:
            sub=[x for x in tmp if group=='all' or group=='only_'+x['target'] or group.startswith('exclude_') and group!='exclude_'+x['target']]
            for k in metrics:
                vec=[x[k] for x in sub if x[k] is not None]
                if vec:
                    by.append(dict(branch=br,arm=a,control=b,scope=group,metric=k,eligible=len(sub),
                                   paired=len(vec),mean_paired_delta=statistics.mean(vec),positive=sum(v>0 for v in vec)))
    save(out,'paired_runs.csv',ds)
    save(out,'effects.csv',by)
    print('runs:',len(rows),'paired:',len(ds))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    reduce(a.root,a.out)
