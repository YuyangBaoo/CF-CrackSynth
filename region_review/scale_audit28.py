"""Post-outcome diagnostic. Exact empirical error of an average over any number of whole lots."""
from pathlib import Path
import argparse,itertools,json,math
import numpy as np
from results28 import OLD,TEST,lots
from audit28 import validate


def ms(error,k):
    """Mean squared error over all k-subsets of the observed lots, averaged over fits."""
    L=len(error)
    assert 1<=k<=L
    v=np.var(error,axis=0,ddof=1)if L>1 else np.zeros(error.shape[1])
    return float((np.mean(error,0)**2+(1/k-1/L)*v).mean())


def small_test():
    x=np.arange(33,dtype="f8").reshape(11,3)**1.2
    x-=x.mean(0)+[2.,-1.,7.]
    for k in range(1,12):
        got=ms(x,k)
        exhaustive=np.mean([np.mean(x[list(q)].mean(0)**2)for q in itertools.combinations(range(len(x)),k)])
        np.testing.assert_allclose(got,exhaustive,atol=1.e-10)
    print("All 2047 nonempty subsets checked")


def prep(root,k):
    with np.load(root/("dev" if k in OLD else "data")/(k+"0.npz")) as f:
        v={a:f[a]for a in f.files if a!="hist"}
    a,marked,future=validate(root,k,v)
    l=v["lot"]
    n=lots(l,(v["posneg"].sum(1)+v["counts"])[:,None])
    out={}
    for code,m in (("reference",future),("withdrawal",a["miss"]),("reuse",a["biased"])):
        for j,name in enumerate(("gain_over_decoder","gain_over_self","remaining_misses")):
            x=(m[:,:,j]-m[:,:,2])if j<2 else m[:,:,j]
            out.setdefault(name,{})[code]=lots(l,x)*10000/n
    return out


def describe(table,history):
    target=table["reference"]
    errors={k:x-target for k,x in table.items()if k!="reference"}
    errors.update(zero=-target,previous=history-target)
    out=dict(reference=float(target.mean()),previous_estimate=float(np.mean(history)),lots=len(target))
    for k,v in errors.items():
        out[k]=dict(signed=float(v.mean()),mae=float(np.mean(abs(v))),
                    rms=[math.sqrt(ms(v,m))for m in range(1,len(target)+1)])
    return out


def pooled(blocks):
    out={}
    for measure in next(iter(blocks.values())):
        if measure=="lots":continue
        if measure in ("previous_estimate","reference"):
            out[measure]=float(np.mean([b[measure]for b in blocks.values()]))
            continue
        e=[p[measure]for p in blocks.values()]
        k=min(len(v["rms"])for v in e)
        # Error is evaluated within each archive, not after cancellation across archives.
        out[measure]=dict(signed=float(np.mean([v["signed"]for v in e])),
                          mae=float(np.mean([v["mae"]for v in e])),
                          rms=np.sqrt(np.mean([np.square(v["rms"][:k])for v in e],0)).tolist())
    return out


def main(p):
    small_test()
    data={k:prep(p.data,k)for k in OLD+TEST}
    audit=json.loads(p.audit.read_bytes())
    results={}
    for name in data[TEST[0]]:
        # Constant by source fit, from all eight preceding collections with equal archive weights.
        historical=np.mean([data[k][name]["reference"].mean(0)for k in OLD],0)
        full={k:describe(data[k][name],historical)for k in TEST}
        full["primary"]=pooled({k:full[k]for k in TEST[:2]})
        for k,row in full.items():
            field=("review_" if name=="remaining_misses"else name.split("_")[-1]+"_gain_")
            for code,m in (("withdrawal","withdraw"),("reuse","reuse")):
                for unit in ("mae","signed"):
                    np.testing.assert_allclose(row[code][unit],audit[k][field+m+"_"+unit][0],atol=1e-8)
        results[name]=full
        print(name)
        for code in ("withdrawal","reuse","zero","previous"):
            u=full["primary"][code]
            print(code,"signed, MAE, RMS at 1/2/4/8/16/32 lots",np.round([u["signed"],u["mae"]]+u["rms"][0:1]+[u["rms"][i-1]for i in (2,4,8,16,32)],4))
    p.output.write_text(json.dumps(results,allow_nan=False,indent=1)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("audit",type=Path)
    parser.add_argument("output",type=Path)
    main(parser.parse_args())
