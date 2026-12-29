"""Read the post-hoc audit exports. Keep every teacher-image combination.
Cluster bootstrap samples file-derived parents WITHIN target, retaining all
views and teachers. Intervals describe case variability conditional on fixed
datasets/models, not a population of domains or the effect of training."""
from pathlib import Path
from collections import defaultdict
import csv,json
import numpy as np
KEYS=('gt','neg','both','any','gtpos','half','all','component_n','component_half','gt_ignore','gt_unsure')
def load(folder,rel):
    with (folder/rel).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(folder,file,rows):
    with (folder/file).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
def ratio(a,b):return a/b if b else None
def summary(rows):
    q={k:sum(int(r[k]) for r in rows) for k in KEYS}
    assert q['gt']==q['both']+q['gt_unsure']+q['gt_ignore']
    q.update(contamination=ratio(q['both'],q['neg']),miss_fraction=ratio(q['both'],q['gt']),
             incidence_positive=ratio(q['any'],q['gtpos']),images=len({r['uid'] for r in rows}),
             parents=len({r['parent'] for r in rows}),contexts=len(rows))
    return q
def cluster(rows,reps=2000,seed=9187):
    rng=np.random.default_rng(seed)
    vals=np.zeros((reps,3))
    for t in sorted(set(r['target'] for r in rows)):
        g=defaultdict(lambda:np.zeros(3))
        for r in rows:
            if r['target']==t:
                g[r['parent']]+=np.array([int(r['both']),int(r['gt']),int(r['neg'])])
        x=np.stack([g[k] for k in sorted(g)])
        weights=rng.multinomial(len(x),np.full(len(x),1/len(x)),size=reps)
        vals+=weights@x
    if (vals[:,1:]<=0).any():raise ValueError('empty denominators')
    return np.quantile(vals[:,0,None]/vals[:,1:],[.025,.975],axis=0)
def calc(root,out):
    out.mkdir(exist_ok=False,parents=True)
    old=load(root,'gt_cross2/screen512.csv')
    grid=load(root,'gt_cross2/training_grid.csv')
    inserts=load(root,'gt_cross2/insertions.csv')
    raw=load(root,'gt_cross2/raw_labels.csv')+load(root,'gtval/raw_validation.csv')
    val=load(root,'gtval/independent_screen.csv')
    csf=load(root,'gtvalcsf/independent_screen.csv')
    assert len({r['uid'] for r in raw})==983 and all(int(r['diff'])==0 for r in raw)
    assert all((x['uid'],x['source'],x['gt'])==(y['uid'],y['source'],y['gt']) for x,y in zip(val,csf))
    used=set(r['parent'] for r in old)
    raw_flagged=set(r['uid'] for r in raw if int(r['nonbinary_cfd_pixels'])>0)
    strict=lambda rs:[r for r in rs if r['parent'] not in used]
    samples={'archived_512':old,'training_grid':grid,'old_retained': [r for r in old if int(r['kept'])],
             'archived_without_c500':[r for r in old if r['target']!='crack500'],
             'real_validation':val,'csf_validation':csf,
             'real_disjoint':strict(val),'csf_disjoint':strict(csf),
             'real_disjoint_no_ambig_cfd':[r for r in strict(val) if r['uid'] not in raw_flagged],
             'csf_disjoint_no_ambig_cfd':[r for r in strict(csf) if r['uid'] not in raw_flagged],
             'archived_no_ambig_cfd':[r for r in old if r['uid'] not in raw_flagged]}
    assert len(samples['real_disjoint'])==1912
    total=[];domains=[];transfers=[]
    for k,rows in samples.items():
        assert len(set((r['uid'],r['source']) for r in rows))==len(rows)
        sm=summary(rows)
        ci=cluster(rows)
        tr=[]
        for t in sorted(set(r['target'] for r in rows)):
            sub=[r for r in rows if r['target']==t]
            domains.append(dict(audit=k,target=t,**summary(sub)))
            for s in sorted(set(r['source'] for r in sub)):
                tr.append(dict(audit=k,source=s,target=t,**summary([r for r in sub if r['source']==s])))
        transfers.extend(tr)
        sm.update(unweighted_routes_miss=float(np.mean([r['miss_fraction'] for r in tr])),
                  unweighted_routes_contamination=float(np.mean([r['contamination'] for r in tr])),
                  miss_lo=ci[0,0],miss_hi=ci[1,0],cont_lo=ci[0,1],cont_hi=ci[1,1])
        total.append(dict(audit=k,**sm))
    write(out,'totals.csv',total)
    write(out,'by_target.csv',domains)
    write(out,'by_transfer.csv',transfers)
    overlap=[r for r in samples['real_validation'] if r['parent'] in used]
    write(out,'excluded_from_strict_validation.csv',overlap)
    insert_info=[]
    for t in ['all']+sorted(set(r['target'] for r in inserts)):
        group=[r for r in inserts if t=='all' or r['target']==t]
        vals={k:sum(int(r[k]) for r in group) for k in ['core','core_gt','support','support_gt','v_gt','outside_gt']}
        assert vals['v_gt']==vals['support_gt']+vals['outside_gt']
        insert_info.append(dict(target=t,pairs=len(group),pair_core_overlap=sum(int(r['core_gt'])>0 for r in group),
                                pair_support_overlap=sum(int(r['support_gt'])>0 for r in group),**vals))
    write(out,'insert_summary.csv',insert_info)
    print('audits:',len(total),'unique raw labels:',len(raw),'ambiguous CFD:',len(raw_flagged))
    for r in total[:8]:
        print(r['audit'],r['images'],r['contexts'],*[round(100*r[k],4) for k in
               ('miss_fraction','miss_lo','miss_hi','contamination','unweighted_routes_miss')])
    print(insert_info[0])
    return total
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    calc(a.input,a.out)
