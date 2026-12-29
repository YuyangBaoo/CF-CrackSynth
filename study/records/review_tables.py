"""Recompute the finite-budget two-list comparison from sparse, verified ledgers.
A review unit is one input image (one crop where the input was a crop).
Cohort means are equal over fitted runs. A counterexample to average superiority
is retained. The certificate is a sharp upper bound on loss in raw cell or image
counts to the better of two lists and does not concern area, time or H.
"""
from pathlib import Path
import sys
import numpy as np
import aggregate as ag
import review_choice as rc
import review_evidence as re
NAMES=('anchor','probe','H','merge','split','protected')
def evidence(path,truth):
    with np.load(path,allow_pickle=False) as f:
        a,b,h=(f[k] for k in re.NAMES)
        ii,v,total=f['indices'],f['positive'],f['total_image']
    n=len(total);assert 6*n==len(a)==len(b)==len(h) and total.max()<=256**2 and total.min()>=0
    assert np.array_equal(ii,np.unique(np.concatenate([a,b,h])))
    assert ii.min()>=0 and ii.max()<n*256 and v.min()>=0 and v.max()<=256
    groups=np.arange(n*256)//256
    m=np.full(n*256,-1,dtype=int);m[ii]=v
    assert np.all(np.bincount(ii//256,weights=v,minlength=n)<=total)
    for q in (5,6):
        k=q*n
        x,y,z=(u[:k] for u in (a,b,h))
        primary,cert=rc.choose(x,y,groups)
        assert len(primary)==k
        choices=[x,y,z,rc.interleave(x,y),rc.even_split(x,y),primary]
        rows={}
        for lab,pick in zip(NAMES,choices,strict=True):
            assert len(set(pick))==len(pick)==k
            cnt=m[pick];assert cnt.min()>=0
            hits=int((cnt>0).sum());reached=len(set(groups[pick[cnt>0]]))
            card_loss,img_loss=rc.risk(x,y,pick,groups)
            if lab=='protected':assert (card_loss,img_loss)==(cert['worst_cards'],cert['worst_images'])
            ref=int(cnt.sum());pos=int((total>0).sum());w=int(total.sum())
            blank=int((total[groups[pick]]==0).sum())
            if lab in re.NAMES:
                prev=truth[lab][str(q)]
                expected=dict(n_parents=n,cards=k,positive_cards=hits,positive_parents=pos,reached_parents=reached,
                  captured_pixels=ref,reference_pixels=w,cards_without_reference=k-hits,cards_on_empty_parents=blank,
                  selected_hash=re.hash_index(pick))
                for kk,vv in expected.items():assert vv==prev[kk],(kk,vv,prev[kk],path)
            rows[lab]=dict(n=n,positive_images=pos,k=k,common=cert['common'],shared=cert['common']/k,d=cert['disagree'],
                hit_count=hits,hit=hits/k,reach_count=reached,reach=reached/pos,empty_count=k-hits,no_reference=1-hits/k,
                empty_image_cards=blank,empty_image_rate=blank/k,captured_pixels=ref,capture=ref/w,
                represented=len(set(groups[pick])),worst_cards=card_loss,worst_images=img_loss,
                max_hit_loss_rate=card_loss/k,max_image_loss_per_input=img_loss/n,
                keeps_common=int((set(x)&set(y))<=set(pick)))
        assert rows['split']['worst_cards']==cert['worst_cards']
        assert rows['split']['worst_images']>=cert['worst_images']
        for lab,r in rows.items():
            for metric,name in [('hit_count','lost_cards'),('reach_count','lost_images'),('hit','hit_gap'),
                               ('reach','reach_gap'),('capture','capture_gap')]:
                r[name]=max(rows['anchor'][metric],rows['probe'][metric])-r[metric]
            assert r['lost_cards']<=r['worst_cards'] and r['lost_images']<=r['worst_images']
            yield dict(q=q,method=lab,**r)
def summarize(runs,keys):
    for vals,z in sorted(ag.grouping(runs,keys).items()):
        row=dict(zip(keys,vals),runs=len(z))
        for name in z[0]:
            if name in ('branch','source','target','seed','stage','q','method'):continue
            row[name]=ag.ave(r[name] for r in z)
        for name in ('hit','reach','capture','worst_cards','worst_images','hit_gap','reach_gap'):
            row['min_'+name]=min(r[name] for r in z);row['max_'+name]=max(r[name] for r in z)
            row['seed_sd_'+name]=ag.sd([ag.ave(r[name] for r in z if r['seed']==k) for k in ag.K])
        yield row
def comparisons(runs):
    grouped=ag.grouping(runs,('stage','branch','source','target','seed','q'))
    answers=[]
    for key,rows in sorted(grouped.items()):
        x={r['method']:r for r in rows}
        assert set(x)==set(NAMES)
        b=x['protected']
        for name in NAMES[:-1]:
            r=x[name]
            answers.append(dict(**dict(zip(('stage','branch','source','target','seed','q'),key)),method=name,
               **{j:b[j]-r[j] for j in ('hit','capture','reach','hit_count','reach_count','worst_images','worst_cards','max_image_loss_per_input','max_hit_loss_rate')},
               fewer_at_risk=int(b['worst_images']<r['worst_images']),more_hits=int(b['hit_count']>r['hit_count']),
               wider_reach=int(b['reach_count']>r['reach_count']),same_reach=int(b['reach_count']==r['reach_count'])))
    for (stage,br,k,label),rr in sorted(ag.grouping(answers,('stage','branch','q','method')).items()):
        vals=dict(stage=stage,branch=br,q=k,first='protected',second=label,n=len(rr))
        vals.update({key:ag.ave(z[key] for z in rr) for key in rr[0] if key not in ('stage','branch','source','target','seed','q','method')})
        yield vals
def run(base,dest,rep=True):
    allrows=[]
    def load(root,spec,stage):
        for rel,digest in sorted(spec.items()):
            path=root/rel;assert ag.sha(path)==digest
            branch,route,file=rel.split('/')
            s,t=route.split('_to_');k=int(Path(file).stem)
            old={}
            for name in re.NAMES:
                if stage=='historical':
                    if branch=='B' and name=='probe':p=base/'strong/scores'/route
                    else:p=base/'retrospective_scores'/branch/route
                elif stage=='replication':p=base/'deep/results'/branch/route
                else:raise ValueError('stage')
                item=p/(name+'_'+str(k)+'.json')
                if stage=='historical':
                    assert ag.sha(item)==prev['source_hashes'][rel][name]
                else:assert ag.sha(item)==new['files'][item.relative_to(base/'deep/results').as_posix()]
                old[name]=ag.read(item)['review']
            for r in evidence(path,old):
                allrows.append(dict(stage=stage,branch=branch,source=s,target=t,seed=k,**r))
    prev=ag.read(base/'reviews/complete.json')
    assert prev['n']==120==len(prev['files'])
    load(base/'reviews',prev['files'],'historical')
    if rep:
        new=ag.read(base/'deep/results/complete.json');assert len(new['ledgers'])==30
        load(base/'deep/reviews',new['ledgers'],'replication')
    assert len(allrows)==(150 if rep else 120)*12
    ag.write(dest/'model.csv',allrows)
    for fname,axes in [('macro',[]),('target',['target']),('seed',['seed']),('direction',['source','target'])]:
        ag.write(dest/(fname+'.csv'),summarize(allrows,['stage','branch','q','method']+axes))
    ag.write(dest/'paired.csv',comparisons(allrows))
    print(len(allrows),'policies x budget x fitted run rows. Original list arithmetic and every bound passed.')
if __name__=='__main__':
    if not __debug__:raise ValueError('assertions required')
    run(*map(Path,sys.argv[1:3]),rep='--past-only' not in sys.argv)
