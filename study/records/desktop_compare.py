"""Compare the actual standalone list code to the separate, frozen evaluation.
Checks ties, shared and disjoint queues, cell order, and attainment of each bound.
This file runs in the working tree, independently of the illustrative image checks.
"""
from pathlib import Path
import hashlib,sys,json,importlib.util,random
import numpy as np
import field_choices as fixed
import review_choice,coverage_choice
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def records(a,p,rng):
    data=[]
    for x,y in zip(a,p,strict=True):
        methods={}
        for v,arm in zip((x,y),('anchor','probe'),strict=True):
            cells=[dict(row=int(i)//16+1,column=int(i)%16+1,score=float(v[i])) for i in rng.permutation(256)]
            methods[arm]=dict(cells=cells)
        data.append(dict(methods=methods))
    return data
def check(folder):
    for f in (review_choice,coverage_choice):
        assert sha(folder/Path(f.__file__).name)==sha(f.__file__)
    sys.path.insert(0,str(folder.resolve()))
    import review_lists as lib
    assert Path(lib.__file__).resolve().parent==folder.resolve()
    rng=np.random.default_rng(984023)
    count=0;selections=0;omissions=0;extras=0;attained=0
    labels=set()
    for n in [1,2,3,5,7,12,15,29,64,105]:
        for pattern in ['equal','tied','same','reverse','mostly','dense','dominant','one','sparse','mirrored']:
            a=rng.random((n,256))
            p=rng.random((n,256))
            if pattern=='equal':a[:]=p[:]=.5
            if pattern=='tied':a=np.round(a,1);p=np.round(p,1)
            if pattern=='same':p=a.copy()
            if pattern=='reverse':p=1-a
            if pattern=='mostly':p=a.copy();p[n-1,0]=1
            if pattern=='dominant':p[0]=a[0]=1
            if pattern=='one':a[:]=.1
            if pattern=='sparse':p[:,8:]=a[:,8:]=0
            if pattern=='mirrored':p=a[::-1].copy()
            scores={k:a for k in fixed.MODES}
            scores['probe']=p
            saved=records(a,p,rng)
            trial=lib.ordered(saved);count+=1
            for q in [5,6]:
                selections+=1
                expect,certificate=fixed.choose(scores,q)
                A=set(expect['anchor']);P=set(expect['probe'])
                assert len(trial[str(q)])==10
                for policy,data in trial[str(q)].items():
                    labels.add(policy)
                    m='protected' if policy=='joint' else policy
                    s=expect[m];cs=certificate[m]
                    assert len(s)==q*n and s.tolist()==data['ids']
                    assert (cs['lost_a'],cs['lost_p'],cs['represented'])==(data['missing_anchor'],data['missing_probe'],data['represented'])
                    sel=set(s)
                    assert data['kept_common']==len(sel&A&P)
                    assert data['external']==len(sel-(A|P))
                    if data['kept_common']<len(A&P):omissions+=1
                    if data['external']:extras+=1
                    # Use precisely the cells one queue omits as positives.
                    # The reported losses must be attained separately for the two utilities.
                    for name,attr,utility in [('card_bound','exposed',len),('image_bound','exposed_images',lambda v:len({x//256 for x in v}))]:
                        values=[]
                        for ref in [A,P]:
                            y=ref-sel
                            values.append(max(utility(A&y),utility(P&y))-utility(sel&y))
                        assert data[attr]==cs[name]==max(values)
                        attained+=1
    assert extras>0 and omissions>0
    fails=0
    for i in range(4):
        v=records(a[:1],p[:1],rng)
        c=v[0]['methods']['anchor']['cells']
        if i==0:c[1]['score']=float('nan')
        if i==1:c[1]=c[0].copy()
        if i==2:c.pop()
        if i==3:v.clear()
        try:lib.ordered(v)
        except ValueError:fails+=1
    assert fails==4
    return dict(test='code comparison only, generated arrays without photographs',seed=984023,
                batches=count,policy_budget_sets=selections*len(labels),policies=sorted(labels),
                bounds_attained=attained,with_external_cells=extras,with_common_cells_dropped=omissions,
                invalid_cases_rejected=fails,code={f.name:sha(f) for f in [Path(__file__).with_name('field_choices.py'),Path(__file__).with_name('review_comparators.py'),
                    *(folder/n for n in ['review_lists.py','allocation.py','review_choice.py','coverage_choice.py'])]})
if __name__=='__main__':
    assert __debug__
    print(json.dumps(check(Path(sys.argv[1])),ensure_ascii=False,indent=1))
