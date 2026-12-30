"""Retrospective diagnostic: frozen higher-performing U-MiT predictions.
The full ROC results were available at design. This is not part of the
prospective 180 comparisons. Neither the model nor the audit parameters
change. The same 2,048 probes are used. No new choice can feed the primary.
"""
import sys
from pathlib import Path
import numpy as np
from one_identity import load, save, digest
from survey_pair import partial_rank, compare, estimates, expand
from survey_verify import csvout, match, sign

PAIRS = ("direct", "union_shuffle", "replay", "original")
IDXS = [f"{i}_{j}" for i in range(5) for j in range(3)]
PANELS = ("tunnel","sz")


def generate(dest, d, receipt, sources="01234", seeds="012"):
    import decoder_freeze as df
    import decoder_check as dc
    import generalize as gen
    import anchors
    from field_engine import checked, inventory
    from field_stats import arrayhash, totals
    from survey_run import roster, reach, Disclose

    assert d in PANELS
    folder, m, old, book = roster(d, receipt)
    lab = Path(dest)/d
    assert not lab.exists()
    lab.mkdir(parents=True)
    meta = load(Path("sealed")/d/"cumulative.json")["panel"]
    root = Path("unmasked")/"strong"/d
    assert meta["manifest"] == m
    state = {k:(path,v) for k,path,v in inventory(
        "strong", old, book, d, ["union",*PAIRS])}
    assert len(state)==61
    net,head,orig = df.prepare()
    assert anchors.state_hash(orig)==load("models.json")["original"]["tail"]
    w = checked(folder/"manifest.json",m)
    assert digest(folder/"x.npy")==w["files"]["x"]
    xx = np.load(folder/"x.npy",mmap_mode="r")
    total = totals(np.load(folder/"hw.npy"))
    assert int(total.sum())==meta["population"]
    trial = reach(d,folder,total)
    assert trial[1]==meta["sample"]
    bank = dc.features(net,xx,head,host=True)

    def one(k):
        base,v = state[k]
        model = orig if base is None else gen.load_state({"state":v["tensor"]},base)
        assert anchors.state_hash(model)==v["tensor"]
        head.load_state_dict(model)
        raw=dc.predict(head,bank)
        note=dict(tensor=v["tensor"],scope="strong",source=v["source"],
                  scores=arrayhash(raw),seed=v["seed"],arm=v["arm"])
        check=load(root/(k+".json"))
        match(dict(note,N=meta["population"]),check,meta)
        reader = Disclose(folder)
        out = partial_rank(raw,total,reader,note,k,lab)
        assert reader.draws==len(out[0].ids)
        return out

    before=one("original")
    for i in sources:
        for j in seeds:
            idx=i+"_"+j
            assert idx in IDXS
            pair=one(idx+"_union")
            comp={}
            for key in PAIRS:
                alt=before if key=="original" else one(idx+"_"+key)
                comp[key]=compare(pair,alt,trial,int(total.sum()),len(total),0.025)
                del alt
            save(lab/(idx+".json"),dict(meta=meta,spec=idx,results=comp))
            print("complete",d,idx,flush=True)


def replay(root,unmasked,sealed,dest,subset="all"):
    rows=[]
    for d in PANELS:
        lab=Path(root)/d
        if subset!="all" and not lab.exists():
            continue
        meta=load(Path(sealed)/d/"cumulative.json")["panel"]
        truth=Path(unmasked)/"strong"/d
        cache={}
        out=[]
        for spec in IDXS if subset=="all" else [subset]:
            checks=load(lab/(spec+".json"))
            assert checks["meta"]==meta and checks["spec"]==spec
            for test in PAIRS:
                q=checks["results"][test]
                a,b=spec+"_union",test if test=="original" else spec+"_"+test
                assert (a,b,q["N"])==(q["first"],q["second"],meta["population"])
                assert q["probe"]==meta["sample"]
                for k in (a,b):
                    if k not in cache:
                        orig=load(truth/(k+".json"))
                        path=lab/(k+".npz")
                        got=load(path.with_suffix(".json"))
                        assert digest(path)==got["curve"]
                        match(got,orig,meta)
                        c=expand(path)
                        assert got["known_neg"]==int(c.n[-1]) and got["known_pos"]==int(c.p[-1])
                        r=c.exact(orig["N"])/orig["P"]
                        assert abs(float(r)-orig["cuts"]["0.01"]["r"])<1.e-11
                        cache[k]=(c,orig["N"],r)
                x,ct,r1=cache[a]
                y,cn,r2=cache[b]
                assert ct==cn
                z=estimates(x,y,q["N"],q["tail"],q["with_probes"],q["probe"],.025)
                assert z==q["bounds"]
                ci=z["shared"]
                delta=r1-r2
                correct=sign(delta)
                guess=z["direction"]
                cover=bool(ci and ci["lo"]<=float(delta)<=ci["hi"])
                assert cover or not(z["negative_lower"]<=ct<=z["negative_upper"])
                record=dict(panel=d,match=spec,control=test,decision=guess,
                    pp=100*float(delta), reference=correct,
                    covered=int(cover),wrong=int(guess!=0 and guess!=correct),
                    lower=100*ci["lo"] if ci else None,upper=100*ci["hi"] if ci else None,
                    area=100*q["with_probes"]["pixel_share"],photos=q["with_probes"]["photos"])
                rows.append(record)
                out.append(record)
        for arm in PAIRS:
            a=[v for v in out if v["control"]==arm]
            print(d,arm,len(a),sum(z["decision"]!=0 for z in a),
                  sum(z["wrong"] for z in a),sum(z["covered"] for z in a),
                  round(float(np.median([z["area"] for z in a])),4),flush=True)
    assert len(rows)==120 if subset=="all" else len(rows)==4
    csvout(dest,rows)


if __name__=="__main__":
    {"generate":generate,"replay":replay}[sys.argv[1]](*sys.argv[2:])
