"""Two alternate treatments of the conflicting duplicate masks. Do not touch primary files."""
import argparse
from pathlib import Path
import numpy as np
from collections_data import Source
from estimates import samples
from point_checks.files import read, save, file_sha, verify
from point_checks.design import Plan
from point_checks import checks

PANELS = ("a12","brazil")
FOLDER = Path("duplicate")
STEMS = {"APVD_01.jpg":"APVD_27.jpg","APVD_02.jpg":"APVD_30.jpg","APVD_05.jpg":"APVD_26.jpg",
         "917232_RS_290_290RS294095_19613_RAW.jpg":"917233_RS_290_290RS294095_19615_RAW.jpg"}


def affected(k):
    d = read(Path("surveys")/k/"index.json")
    alts = {Path(a["image"]).name:a for a in d["excluded"] if a["reason"]=="equal-rgb"}
    rows = {}
    for j,r in enumerate(d["rows"]):
        name = Path(r["image"]).name
        if name in STEMS:
            a = alts[STEMS[name]]
            assert r["uid"]==a["uid"] and r["group"]==a["group"]
            rows[j] = {**r, "label":a["label"]}
    assert len(rows)==(3 if k=="a12" else 1)
    return rows


def alternative_checks():
    sums = {}
    FOLDER.mkdir(exist_ok=True)
    for k in PANELS:
        swaps = affected(k)
        with Source(Path("sources"),k) as source:
            for d in range(3):
                _,sites,ans = samples(k,d)
                revised = {str(i):source.at(r,sites[i].pixel) for i,r in swaps.items()}
                assert all(len(v)==len(ans[int(i)]) for i,v in revised.items())
                file = FOLDER/f"{k}{d}.npz"
                np.savez(file, **revised)
                sums[file.name] = file_sha(file)
    save(FOLDER/"checks.json",sums)


def predict():
    import coherent
    from infer_pair import records, evaluate
    model = coherent.load(Path("../data"),range(3))
    hashes = {}
    for k in PANELS:
        idx = list(affected(k))
        for d in range(3):
            _,x,z,loc,_ = records(k,d)
            f = FOLDER/f"{k}{d}.npz"
            verify(f,read(FOLDER/"checks.json")[f.name])
            with np.load(f) as r:
                ans = [r[str(i)] for i in idx]
            a = evaluate(model,np.array(x[idx]),np.array(z[idx]),[loc[i] for i in idx],ans,False)
            dest = FOLDER/f"{k}{d}_prediction.npz"
            np.savez_compressed(dest,**a)
            hashes[dest.name] = file_sha(dest)
    save(FOLDER/"predictions.json",hashes)
    print("replacement estimates ready",file_sha(FOLDER/"predictions.json"))


def score(k,d):
    """Recompute cutoffs and outcomes for every photograph in each affected lot."""
    from point_checks import scores
    from paired_audit import area, hist, calibrate
    from estimates import maps, lot_index
    from reference_scores import regions
    seal = read("assessments/seal.json")
    verify("predictions/seal.json",seal["maps"])
    primary = Path("statistics") / k / f"d{d}.npz"
    with np.load(primary) as z:
        first = {name:z[name] for name in ("sizes","posneg","lot","hist","cut")}
    swaps = affected(k)
    rows,loc,t = samples(k,d)
    variants = FOLDER/f"{k}{d}_prediction.npz"
    verify(variants,read(FOLDER/"predictions.json")[variants.name])
    with np.load(variants) as r:
        alt = {key:r[key] for key in r.files}
    repl = FOLDER/f"{k}{d}.npz"
    verify(repl,read(FOLDER/"checks.json")[repl.name])
    with np.load(repl) as r:
        alt_ans = {int(i):r[i] for i in r.files}
    all_fields = maps(k,d,len(rows))
    lot = lot_index(rows)
    assert np.array_equal(lot,first["lot"])
    with Source(Path("sources"),k) as src:
        for name in ("original","swap","drop"):
            keep = np.array([name!="drop" or i not in swaps for i in range(len(rows))])
            rates = first["hist"].copy()
            sizes = first["sizes"].copy()
            pn = first["posneg"].copy()
            thresholds = first["cut"].copy()
            for l in np.unique(lot[list(swaps)]):
                ix = np.flatnonzero((lot==l)&keep)
                assert len(ix)
                counts = []
                rates[l].fill(0)
                for i in ix:
                    change = name=="swap" and i in swaps
                    y = src.reference(swaps[i] if change else rows[i])
                    expected = alt_ans[i] if change else t[i]
                    assert np.array_equal(y.ravel()[loc[i].pixel],expected)
                    ar = scores.counts(y,loc[i])
                    pn[i] = ar.sum((1,2))
                    counts.append(ar)
                for s in range(3):
                    base = all_fields[f"base{s}"][ix]
                    update = all_fields[f"map{s}"][ix]
                    if name=="swap":
                        for j,i in enumerate(swaps):
                            base[ix==i] = alt[f"base{s}"][j]
                            update[ix==i] = alt[f"map{s}"][j]
                    den = [ar.sum(0) for ar in counts]
                    target = np.array([v[g>=0].sum() for g,v in zip(base,den)])
                    code = np.stack([hist(g,v) for g,v in zip(update,den)])
                    thresholds[ix,s] = calibrate(code,target)
                    for j,i in enumerate(ix):
                        for a,g in enumerate((base[j],update[j])):
                            rates[l,s,a] += scores.histogram(counts[j],g)
                        for a,v in enumerate((base[j]>=0,update[j]>=0,update[j]>=thresholds[i,s])):
                            sizes[i,s,a] = regions(v & (den[j]>0),*counts[j])
            output = dict(sizes=sizes[keep],posneg=pn[keep],lot=lot[keep],hist=rates,cut=thresholds[keep])
            if name=="original":
                for key in first:
                    np.testing.assert_array_equal(first[key],output[key])
            else:
                out = FOLDER/f"{k}{d}_{name}.npz"
                # Store only affected lots. Reinsert them in the public numerical replay.
                affected_lots = np.unique(lot[list(swaps)])
                selected = np.isin(output["lot"],affected_lots)
                np.savez_compressed(out,keep=keep,changed=affected_lots,
                                    hist=rates[affected_lots],sizes=output["sizes"][selected],
                                    posneg=output["posneg"][selected],cut=output["cut"][selected])
                print(k,d,name,file_sha(out),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action",choices=["answers","predict","score"])
    a = p.parse_args()
    if a.action=="answers":
        alternative_checks()
    elif a.action=="predict":
        predict()
    else:
        for panel in PANELS:
            for draw in range(3):
                score(panel,draw)
