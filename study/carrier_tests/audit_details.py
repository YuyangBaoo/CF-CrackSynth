"""CPU validation of the complete, later data release.

Rows of sample-based gains are conditional on the fitted predictors. Changes
are reported in percentage points. A bootstrapped interval measures sensitivity
to the recorded blocks, not confidence in partially disclosed labels.
"""
from pathlib import Path
import csv
import sys
import numpy as np
from one_identity import digest, load
from field_values import points, source_and_queue, close
from survey_verify import csvout, PAIRS

SEALED = "cff9a19e9aff3c7f449d4e880817318c23b7d6e7fa6ef140d2a58cae0093882e"
INPUT = "b83db909ee811ba39b24038249bafaf979f3b7b474152471c9c5148eef884d14"
SOURCES = ("cracktree260", "crack500", "crackls315", "cfd", "s2ds_crack")
SETS = dict(tunnel=(292,918944), sz=(1407,918945))
MATCH = [str(i)+"_"+str(j) for i in range(5) for j in range(3)]
ARMS = dict(all=sorted(set(a for pair in PAIRS.values() for a in pair)),
            additional="source st replay direct_screened v6 v6_unlinked".split(),
            strong="original union direct replay union_shuffle".split())
MEASURES = ("r05", "p05", "r1", "p1", "r2", "p2", "ap16", "ap_lower", "ap_upper",
            "op_fpr", "op_recall", "op_dice_macro", "photo_r", "whole_r", "whole_fpr")


def read(path, n, seed, draws, memory):
    """Validate ROC interpolation and the released image-level counts."""
    v = load(path)
    f = path.with_suffix(".npz")
    assert digest(f) == v["rows_sha256"]
    assert v["seed_resample"] == seed and v["draws"] == draws
    with np.load(f, allow_pickle=False) as z:
        x = dict(z)
    b = x.pop("draws")
    rnd = x.pop("random_recall",None)
    assert b.shape == (draws+1,) and np.isfinite(b[1:]).sum() == v["usable"]
    assert all(u.shape == (n,) for u in x.values())
    assert np.all((b[np.isfinite(b)]>=0) & (b[np.isfinite(b)]<=1))
    positive = x["pos"]>0
    for k in ("pos","neg","random"):
        assert np.array_equal(memory.setdefault(k,x[k]),x[k])
    assert v["identity"] == memory.setdefault("manifest",v["identity"])
    mm = points("",v)
    mm.update(source_and_queue(v,x,dict(nonempty=int(positive.sum()))))
    for letter,den,ref in (("tp","P","pos"),("fp","N","neg")):
        y, u, t = [x[a+"_"+letter] for a in ("roc","whole","tie")]
        q = v["cuts"]["0.01"]
        assert u.sum() == q[letter] and t.sum() == q["tied_"+ref[0]]
        assert np.all(u+t <= x[ref])
        np.testing.assert_allclose(y,u+q["alpha"]*t,atol=1.e-9,rtol=1.e-13)
        close(y.sum()/v[den], b[0] if letter=="tp" else .01)
    close(b[0],mm["r1"])
    mm["photo_r"] = float(np.mean(x["roc_tp"][positive]/x["pos"][positive]))
    return (v, {k:mm[k] for k in MEASURES}, b, rnd)


def limits(x):
    use = np.isfinite(x[1:])
    if use.any():
        low,high = np.percentile(x[1:][use],[2.5,97.5])
    else:
        low,high = None,None
    return dict(r1_pp=x[0], usable=int(use.sum()), low=low, high=high)


def random_check(panel, name, a, b, expected):
    x,y = a[0], b[0]
    spec = x["random"]
    n = SETS[panel][0]
    area = x["P"]+x["N"]
    assert x["random"] == y["random"]
    assert spec["stream"] == SETS[panel][1]+100+int(name[0])*3+int(name[2])
    assert spec["draws"] == 128
    assert area%n == 0 and spec["capacity"] == int(expected["queried"])
    assert spec["count"] == spec["capacity"]//(area//n)
    assert spec["queried"] == spec["count"]*(area//n)
    d = a[-1]-b[-1]
    assert d.shape == (128,) and np.array_equal(np.isfinite(a[-1]),np.isfinite(b[-1]))
    ref = int(expected["reference"])
    signs = np.sign(d)
    ok = np.count_nonzero((signs==ref)&(signs!=0))
    no = np.count_nonzero(~np.isfinite(d))
    err = np.count_nonzero((signs!=ref)&(signs!=0)&np.isfinite(d))
    ties = np.count_nonzero(signs==0)
    assert no+err+ties+ok == 128
    return dict(panel=panel,match=name,photos=spec["count"],area=100*spec["queried"]/area,
                sample=spec["stream"],right=ok,wrong=err,tie=ties,undefined=no)


def run(path_to_reference, dest, primary, more=None):
    with Path(path_to_reference).open(encoding="utf8",newline="") as f:
        ref = {(r["panel"],r["match"],r["test"]):r for r in csv.DictReader(f)}
    assert len(ref)==180
    details, randoms, diffs, fits = [],[],[],[]
    dest = Path(dest)
    dest.mkdir(exist_ok=False,parents=True)
    for panel,(n,seed) in SETS.items():
        state, common, boot = {},{},{}
        for role in ARMS if more else ("all",):
            root = Path(primary if role=="all" else more) / role / panel
            assert len(list(root.glob("*.json"))) == {"all":105,"additional":90,"strong":61}[role]
            for arm in ARMS[role]:
                by_fit = []
                for match in [None] if arm=="original" else MATCH:
                    key = arm if match is None else match+"_"+arm
                    value = read(root/(key+".json"), n, seed, 2000 if role=="all" else 0, state)
                    v, measures, boot_vec, _ = value
                    m = v["model"]
                    assert m["arm"]==arm and m["collection"]==panel
                    assert m["release"]==SEALED and m["locked"]==INPUT
                    if match is not None:
                        assert m["source"]==SOURCES[int(match[0])] and m["seed"]==int(match[-1])
                    else:
                        assert m["source"]=="csf" and m["seed"] is None
                    fits.append(dict(panel=panel,role=role,key=key,arm=arm,source=m["source"],
                        seed=m["seed"],model=m["tensor"],logits=m["logits"],**measures))
                    if role=="all":
                        common[match,arm] = value
                        assert state.setdefault("groups",v["groups"])==v["groups"]
                    by_fit.append(measures)
                details.append(dict(panel=panel, role=role, arm=arm, fits=len(by_fit),
                    **{k:np.mean([v[k] for v in by_fit]) for k in MEASURES}))
        for test,(first,second) in PAIRS.items():
            pairs = []
            for key in MATCH:
                a,b = common[key,first],common[key,second]
                expected = ref[panel,key,test]
                vector = 100*(a[2]-b[2])
                close(vector[0],float(expected["delta"]))
                assert int(np.sign(vector[0]))==int(expected["reference"])
                pairs.append(vector)
                if test=="direct":
                    randoms.append(random_check(panel,key,a,b,expected))
            matrix = np.array(pairs).reshape(5,3,2001)
            boot[test] = matrix.mean(axis=(0,1))
            for src in range(6):
                vals = boot[test] if src==5 else matrix[src].mean(axis=0)
                diffs.append(dict(panel=panel,test=test,source="all" if src==5 else SOURCES[src],
                    groups=state["groups"], **limits(vals)))
        r = [z for z in randoms if z["panel"]==panel]
        print(panel,n,state["groups"],int((state["pos"]>0).sum()),limits(boot["direct"]),
              "whole photos",sum(y["right"] for y in r),sum(y["wrong"] for y in r),
              sum(y["tie"] for y in r),sum(y["undefined"] for y in r))
    for name, rows in [("models",fits),("panel",details),("contrasts",diffs),("random_photos",randoms)]:
        csvout(dest/(name+".csv"),rows)


if __name__=="__main__":
    run(*sys.argv[1:])
