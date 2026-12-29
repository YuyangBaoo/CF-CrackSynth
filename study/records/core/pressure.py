"""Exploratory mechanism diagnostic, conceived after the TUT development check.
No labels enter the screening or model prediction path. Evaluate positive and
negative logit mass of the isolated zero-target BCE term at frozen weights.
Do NOT interpret this as an observed parameter update or a causal effect.
"""
from pathlib import Path
import numpy as np, json,csv
import material as m, scenes, matrix
from audit_archive import save
def components(y,v,p):
    if not (v.shape==p.shape==y.shape and np.isfinite(p).all() and p.min()>=0 and p.max()<=1):
        raise ValueError('aligned probabilities')
    h=y.astype(bool);v=v.astype(bool)
    pp=p.astype(np.float64)
    return dict(gt=int(h.sum()),v=int(v.sum()),n=int(v.size),gt_v=int((h&v).sum()),
                crack_mass=float(pp[h].sum()),bg_mass=float(pp[~h].sum()),
                crack_in=float(pp[h&v].sum()),bg_in=float(pp[(~h)&v].sum()))
def stats(rows):
    a={k:sum(r[k] for r in rows) for k in ['gt','v','n','gt_v','crack_mass','bg_mass','crack_in','bg_in']}
    div=lambda x,y:x/y if y else None
    return dict(n_pairs=len(rows),**a,
       crack_area_retained=div(a['gt_v'],a['gt']),negative_contamination=div(a['gt_v'],a['v']),
       suppression_on_cracks=div(a['crack_in'],a['crack_in']+a['bg_in']),
       unfiltered_share=div(a['crack_mass'],a['crack_mass']+a['bg_mass']),
       crack_mass_retained=div(a['crack_in'],a['crack_mass']),
       background_mass_retained=div(a['bg_in'],a['bg_mass']))
def run(z,oldpath,out,progress=None,device='cuda'):
    """Hold the screen at seed 0. Seed 2 is an archived real or CSF anchor
    of the same source, distinct from both the screener and the seed-1 ranker."""
    with Path(oldpath).open(encoding='utf-8-sig') as f:
        used={r['parent'] for r in csv.DictReader(f)}
    out=Path(out);out.mkdir(exist_ok=False,parents=True)
    roles={r['uid']:r for r in matrix.folds.build(z)}
    rows=[];allstats=[]
    for target in m.D:
        valid=[r for r in matrix.getrows(z,target,'val') if roles[r['sample_id']]['parent'] not in used]
        x=m.arr(z,valid)
        # No label enters the role-specific probability maps.
        for source in m.D:
            if source==target:continue
            for branch in ['real_only','csf50k_full40k']:
                ck,mt=m.checkpoint(z,source,branch,0)
                other,mo=m.checkpoint(z,source,branch,2)
                fp=scenes.get_preds(ck,x,True,device)
                pred=scenes.get_preds(other,x,False,device)
                vs=[scenes.safe(a) for a in fp]
                for r,v,p in zip(valid,vs,pred):
                    uid=r['sample_id']
                    y=m.load(z,r,need_mask=True)[1]
                    rows.append(dict(source=source,target=target,branch=branch,uid=uid,parent=roles[uid]['parent'],
                                     teacher_sha=mt['sha256'],scorer_sha=mo['sha256'],**components(y,v,p)))
                if progress is not None:progress.update(target=target,source=source,branch=branch,n=len(rows))
    assert len(rows)==2*1912 and len({r['uid'] for r in rows})==478
    for branch in ['real_only','csf50k_full40k']:
        part=[r for r in rows if r['branch']==branch]
        for key in ['all','without_crack500']+m.D:
            subset=[r for r in part if key=='all' or (key=='without_crack500' and r['target']!='crack500') or r['target']==key]
            allstats.append(dict(branch=branch,target=key,**stats(subset)))
    save(out,'frozen_gradient.csv',rows);save(out,'gradient_summary.csv',allstats)
    return allstats
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('screen512');p.add_argument('out',type=Path)
    args=p.parse_args()
    matrix.anchors.setup(0)
    f,z=m.open_archive(args.archive)
    with f,z:run(z,args.screen512,args.out)
