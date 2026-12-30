"""Post-outcome threshold sensitivity on the two fixed collections.

A direction need not imply a usable threshold. Compare a count plug-in
to the lower confidence limit at whole score levels. Use the actual probes
first. Also integrate over a new size-2048 sample with the exact binomial
law under each fixed full reference. For this distributional diagnostic
feasibility uses only the fixed prefixes. We deliberately do not tighten
it with the random whole cells touched by the new sample. This keeps every
cutoff a function of just one random integer. There is no independence
assumption across fitted models, photographs or tests within a survey.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.stats import binom
from one_identity import load, save, digest
from rank_envelope import prefix, Curve, signature, probe_interval
from survey_verify import csvout

DRAWS=2048
NAMES=["union","direct"]
KEYS=[f"{i}_{j}" for i in range(5) for j in range(3)]


def budgets(area,seen):
    a,b=max(1,seen["known_neg"]),min(area-1,area-seen["known_pos"])
    assert 0<a<=b<area
    ci=np.asarray([probe_interval(area,k,DRAWS) for k in range(DRAWS+1)])
    L=np.maximum(a,ci[:,0])
    U=np.minimum(b,ci[:,1])
    count=np.array([round(area*k/DRAWS) for k in range(DRAWS+1)],np.int64)
    return {"estimate":np.clip(count,a,b),"protected":np.where(L<=U,L,a)}


def generate(dest, panel, receipt, ids="01234", seeds="012"):
    from survey_run import roster, models, grid_and_area, output, Disclose
    from field_stats import arrayhash
    import anchors
    anchors.setup(0)
    dest=Path(dest)/panel
    dest.mkdir(exist_ok=False,parents=True)
    src,m,old,lock=roster(panel,receipt)
    table=models(panel,old,lock,NAMES)
    grid,t=grid_and_area(src,m,panel)
    N=int(t.sum(dtype=np.int64))
    for i in ids:
        for s in seeds:
            key=i+"_"+s
            path=Path("sealed")/panel/key/"result.json"
            data=load(path)
            cmp=data["comparisons"]["direct"]
            obs=cmp["probe"]["negative"]
            assert cmp["probe"]["draws"]==DRAWS
            registered=load(Path("cutoffs")/panel/(key+".json"))
            assert registered["receipt"]==digest(path)
            first=budgets(N,cmp["tail"])
            given=budgets(N,cmp["with_probes"])
            out={}
            for arm in NAMES:
                k=key+"_"+arm
                scope,base,v=table[k]
                m0=data["records"][k]
                assert v["tensor"]==m0["tensor"] and scope==m0["scope"]
                raw=output(k,v,base,grid)
                assert arrayhash(raw)==m0["scores"]
                read=Disclose(src)
                z=prefix(raw,t,read)
                assert len(z.ids)==read.draws==m0["prefix_cells"]
                assert signature(z.hits)==m0["exposed"] and signature(z.ids)==m0["redacted_ids"]
                curve=Curve.build(z)
                for label,rng in first.items():
                    ix=np.searchsorted(curve.n,rng//100,side="right")-1
                    arr=np.column_stack((curve.n[ix],curve.p[ix]))
                    assert np.all(100*arr[:,0]<=rng) and np.all(np.diff(arr,axis=0)[np.diff(rng)>=0]>=0)
                    out[arm+"_"+label]=arr
                    h=given[label][obs]
                    j=int(np.searchsorted(curve.n,h//100,side="right"))-1
                    single=np.array([curve.n[j],curve.p[j]],np.int64)
                    if label=="protected":
                        ref=registered["results"][arm]["policies"]["verified"]
                        assert list(single)==[ref["fp"],ref["tp"]]
                    out[arm+"_"+label+"_observed"]=single
                del z,curve,raw
            out["receipt"]=np.array(digest(path))
            with (dest/(key+".npz")).open("xb") as f:
                np.savez_compressed(f,**out)
            print(panel,key,flush=True)


def report(root, restricted, reference, target, scope="both"):
    ref=load(reference)["all"]
    rows=[]
    for panel in ("tunnel","sz") if scope=="both" else ("tunnel",):
        for key in KEYS if scope=="both" else ["0_0"]:
            original=Path(restricted)/"sealed"/panel/key/"result.json"
            cmp=load(original)["comparisons"]["direct"]
            quota=load(Path(restricted)/"cutoffs"/panel/(key+".json"))
            assert quota["receipt"]==digest(original)
            with np.load(Path(root)/panel/(key+".npz"),allow_pickle=False) as z:
                assert z["receipt"].item()==digest(original)
                for arm in NAMES:
                    obs=cmp["probe"]["negative"]
                    m=ref[panel][key+"_"+arm]
                    b,p=m["N"],m["P"]
                    N=b+p
                    assert cmp["N"]==N
                    mass=binom.pmf(np.arange(DRAWS+1),DRAWS,b/N)
                    assert abs(float(mass.sum())-1)<1.e-11
                    first=budgets(N,cmp["tail"])
                    given=budgets(N,cmp["with_probes"])
                    for label in ("estimate","protected"):
                        c=z[arm+"_"+label]
                        assert c.shape==(DRAWS+1,2) and np.all(c>=0)
                        assert np.all(100*c[:,0]<=first[label]) and np.all(c[:,1]<=p)
                        x,y=z[arm+"_"+label+"_observed"]
                        assert int(x)*100<=given[label][obs]
                        if label=="protected":
                            e=quota["results"][arm]["policies"]["verified"]
                            assert x==e["fp"] and y==e["tp"]
                        if given[label][obs]==first[label][obs]:
                            assert list(c[obs])==[x,y]
                        over=100*c[:,0]>b
                        if label=="protected":
                            assert float(mass[over].sum())<=.0125+1.e-10
                        rows.append(dict(panel=panel,match=key,arm=arm,rule=label,
                            observed_neg=obs,fp=x,tp=y,realized_fpr_pct=100*x/b,
                            realized_recall_pct=100*y/p,exceeded=int(100*x>b),
                            expected_recall_pct=100*float(c[:,1]@mass)/p,
                            expected_fpr_pct=100*float(c[:,0]@mass)/b,
                            exceed_probability=float(mass[over].sum())))
        for label in ("estimate","protected"):
            t=[z for z in rows if z["panel"]==panel and z["rule"]==label]
            print(panel,label,len(t),sum(v["exceeded"] for v in t),
                  *[round(float(np.mean([v[k] for v in t])),7) for k in [
                    "realized_fpr_pct","realized_recall_pct","expected_fpr_pct",
                    "expected_recall_pct","exceed_probability"]])
    csvout(target,rows)


if __name__=="__main__":
    {"generate":generate,"report":report}[sys.argv[1]](*sys.argv[2:])
