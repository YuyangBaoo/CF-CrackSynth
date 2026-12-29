"""Exploratory diagnosis of the locked 480-photo panel, after primary results.
All negative pixels are identical across the three nested class sets. Subtract
the nested positive histograms to partition the original recall at its original
operating point. A mutually exclusive partition gives priority to category 2,
then 3, then 4. This does not change the original union, fit, score or test.
Photo-mean recall uses a global 1%-FPR cutoff for each run, not 1% per photo.
Deletion ranges are influence diagnostics, not confidence intervals.
"""
import sys,itertools
from pathlib import Path
import numpy as np
import aggregate as ag
import panel_localization as pl
TAG=['2','3_not_2','4_only','union']
def summarize(rows,axes):
    for key,sub in sorted(ag.grouping(rows,axes).items()):
        out=dict(zip(axes,key),n_models=len(sub))
        for f in sub[0]:
            if f not in ['arm','class_code','seed','source','stratum']:
                out[f]=ag.ave(q[f] for q in sub)
        yield out
def run(root,out):
    ready=ag.read(root/'panelcache/ready.json')
    parents=ready['items'];l=len(parents)
    complete=ag.read(root/'panelresults/complete.json')
    spec=ag.read(root/'photo_reports/complete.json')
    assert spec['index']==ag.sha(root/'panelresults/complete.json') and spec['script']==ag.sha(Path(pl.__file__))
    assert complete['lock']==ready['lock']==ag.sha(root/'freeze.json')
    assert len(complete['runs'])==195 and l==480
    mass=np.array([r['mask_mass'] for r in parents],dtype=np.int64)
    neg=mass[:,0];g=mass[:,1:8].sum(1)
    c2=mass[:,[1,3,5,7]].sum(1);c3=mass[:,[2,6]].sum(1);c4=mass[:,4]
    assert np.all(c2+c3+c4==g)
    composition=[]
    for tag,y in zip(TAG,[c2,c3,c4,g],strict=True):
        u=np.sort(y)[::-1];share=u/y.sum()
        composition.append(dict(class_code=tag,images=int((y>0).sum()),pixels=y.sum(),share=y.sum()/g.sum(),
              max_photo=share[0],top5=share[:5].sum(),top10=share[:10].sum(),images_half=int(np.searchsorted(share.cumsum(),.5)+1),
              herfindahl=(share**2).sum(),effective_images=1/(share**2).sum()))
    ag.write(out/'composition.csv',composition)
    site=np.array([v['meta']['site_group'] for v in parents])
    structure=np.array([v['meta']['structure_group'] for v in parents])
    sdup=np.array([v['meta']['site_overlap'] for v in parents])
    tdup=np.array([v['meta']['structure_overlap'] for v in parents])
    assert np.all((site!='')==sdup)
    strata={'all':np.ones(l,bool),'without_net':c3==0,'with_net':c3>0,
       'site_missing':site=='','site_shared':sdup,'structure_missing':structure=='','structure_shared':tdup,
       'structure_no_match':(structure!='')&~tdup}
    metadata=[]
    for name,mask in strata.items():
        valid=mask&(g>0)
        metadata.append(dict(stratum=name,n=int(mask.sum()),positive=int(valid.sum()),gt=g[mask].sum(),negative=neg[mask].sum(),
            gt_share=g[mask].sum()/g.sum(),net_share=c3[mask].sum()/g[mask].sum() if valid.any() else None,
            site_ids=len(set(site[mask])-{''}),structure_ids=len(set(structure[mask])-{''})))
    ag.write(out/'context.csv',metadata)
    cols=[];slices=[];pairs={};est={};unit={};armmap={}
    for rel,digest in sorted(complete['runs'].items()):
        p=root/'panelresults'/rel;assert ag.sha(p)==digest
        j=ag.read(p);key=(j['arm'],j['source'],j['seed'])
        f=p.with_suffix('.stats.npz');assert ag.sha(f)==j['sha256']
        with np.load(f,allow_pickle=False) as a:
            full=a['pooled'].astype(np.int64);two,one=a['sensitivity'].astype(np.int64);op=a['operating']
        assert np.array_equal(full[0],one[0]) and np.array_equal(two[0],one[0])
        assert int(full[0].sum())==int(neg.sum()) and int(full[1].sum())==int(g.sum())
        cut,frac,rec=pl.boundary(full)
        assert abs(j['aggregate']['234']['budgets']['0.01']['recall']-rec)<1.e-12
        components=[one[1],two[1]-one[1],full[1]-two[1],full[1]]
        cell=[];scores=[]
        for v,c in zip(components,composition,strict=True):
            assert v.min()>=0 and v.sum()==c['pixels']
            hit=v[cut+1:].sum()+frac*v[cut]
            cell.append(hit/g.sum());scores.append(hit/v.sum())
            cols.append(dict(arm=key[0],source=key[1],seed=key[2],class_code=c['class_code'],r1=scores[-1],
                        contribution=cell[-1],weight=c['share'],hits=hit))
        assert abs(sum(cell[:3])-rec)<1.e-12 and abs(cell[3]-rec)<1.e-12
        assert abs(scores[0]-j['aggregate']['2']['budgets']['0.01']['recall'])<1.e-12
        assert abs((cell[0]+cell[1])*g.sum()/(g.sum()-c4.sum())-j['aggregate']['23']['budgets']['0.01']['recall'])<1.e-12
        unit[key]=np.column_stack((scores,cell))
        loc=root/'photo_reports'/(p.stem+'.npz')
        assert ag.sha(loc)==spec['files'][loc.name]
        with np.load(loc,allow_pickle=False) as h:
            assert h['cut'].item()==cut and abs(h['fraction'].item()-frac)<1.e-14 and h['stats'].item()==j['sha256']
            fp,tp=(h['high']+frac*h['tie']).T
            pairs[key]=[h['photo'],h['shard']]
        assert abs(tp.sum()/g.sum()-rec)<1.e-12 and abs(fp.sum()/neg.sum()-.01)<1.e-12
        assert (neg>0).all() and np.all(tp<=g) and np.all(fp<=neg)
        assert np.array_equal(op[:,2],g) and np.array_equal(op[:,3],neg)
        est[key]=rec
        armmap.setdefault(key[0],[]).append(key)
        for name,ix in strata.items():
            sel=ix&(g>0)
            row=dict(arm=key[0],source=key[1],seed=key[2],stratum=name,
                pooled_r=tp[sel].sum()/g[sel].sum() if sel.any() else None,
                mean_r=np.mean(tp[sel]/g[sel]) if sel.any() else None,
                median_r=np.median(tp[sel]/g[sel]) if sel.any() else None,
                missed_fraction=float((tp[sel]==0).mean()) if sel.any() else None,
                pooled_fpr=fp[ix].sum()/neg[ix].sum(),mean_fpr=np.mean(fp[ix]/neg[ix]),
                median_fpr=np.median(fp[ix]/neg[ix]),over1=np.mean(fp[ix]>.01*neg[ix]),
                over5=np.mean(fp[ix]>.05*neg[ix]),max_fpr=np.max(fp[ix]/neg[ix]),
                source_r=op[sel,0].sum()/g[sel].sum() if sel.any() else None,
                source_fpr=op[ix,1].sum()/neg[ix].sum(),source_blank_alarm=(op[ix&(g==0),1]>0).mean() if (ix&(g==0)).any() else None)
            slices.append(row)
    ag.write(out/'class_runs.csv',cols)
    ag.write(out/'class.csv',summarize(cols,['arm','class_code']))
    ag.write(out/'stratum_runs.csv',slices)
    ag.write(out/'strata.csv',summarize(slices,['arm','stratum']))
    comp=[];omit=[];raw=[]
    contrasts=[tuple(c) for c in ag.cfg()['cif']['contrasts']]+[('H','anchor'),('probe','H'),('v6','anchor'),('probe','photo')]
    assert all(len(a)==15 for a in armmap.values())
    for a,b in contrasts:
        ix=[((a,s,k),(b,s,k)) for s,k in itertools.product(ag.D,ag.K)]
        diff=np.mean([unit[x]-unit[y] for x,y in ix],axis=0)
        full=np.mean([est[x]-est[y] for x,y in ix])
        assert abs(sum(diff[:3,1])-full)<1e-12
        for i,c in enumerate(TAG):
            comp.append(dict(first=a,second=b,class_code=c,delta_r=diff[i,0],delta_contribution=diff[i,1]))
        for k,kind in enumerate(('photo','shard')):
            v=np.mean([pairs[x][k]-pairs[y][k] for x,y in ix],axis=0)
            omit.append(dict(first=a,second=b,unit=kind,n=len(v),estimate=full,minimum=min(v),maximum=max(v),
                       positive=int((v>0).sum()),max_absolute_shift=np.abs(v-full).max(),sign_switch=int(((v*full)<0).sum())))
            for i,val in enumerate(v):
                raw.append(dict(first=a,second=b,unit=kind,ordinal=i+1,estimate=full,after_omission=val,change=val-full))
    ag.write(out/'difference.csv',comp);ag.write(out/'influence.csv',omit);ag.write(out/'deletions.csv',raw)
    print('Verified additive R1 for all',len(complete['runs']),'models. No test scores recomputed.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    run(*map(Path,sys.argv[1:]))
