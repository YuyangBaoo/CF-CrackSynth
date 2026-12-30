"""Check matched state, masks, per-panel scores and paired interactions.

Internal and field observations in this module are diagnostic. These fields
were used earlier. No new-cohort files are accepted as evidence here.
"""
from pathlib import Path
import sys
from itertools import product
import numpy as np
from one_identity import digest, load
from survey_verify import csvout
from restore_report import PANELS, LARGE, STARTS
from audit_details import read, limits

APPROACHES = ("union", "union_self")
PHOTOS = dict(uk=100, bridge=975, concrete=379, distress=230)


def verify(loc, extension, target):
    lab = Path(loc)
    newer = Path(extension)
    out = Path(target)
    out.mkdir(exist_ok=False,parents=True)
    paths = {}
    collect = []
    runs = []
    for d,s in PANELS.items():
        shared = {}
        for i in STARTS:
            for a in ("direct","union","union_self",*LARGE,*[k+"_"+v for k,v in product(LARGE,APPROACHES)]):
                extra = a not in ("direct","union","union_self",*LARGE)
                method = i+"_"+a+".json"
                ref = (newer/"trial_matched" if extra else lab/"trial_tiles")/"fit"/method
                meta = load(ref)
                base = newer/"matched_fields" if extra else lab/"trial_fields"
                pp = base/d/method
                v, vals, y, rng = read(pp, PHOTOS[d], s, 2000, shared)
                assert rng is None and np.isfinite(y).all() and v["usable"]==2000
                z = v["model"]
                assert (z["record"],z["tensor"]) == (digest(ref),meta["state"])
                assert (z["collection"],z["arm"],z["cut"]) == (d,a,meta["source_val"]["threshold"])
                assert z["seed"]==int(i[-1]) and z["source"]==meta["source"]
                if extra:
                    tag = a.split("_")[0]
                    assert meta["direct"] == digest(lab/"trial_tiles"/"fit"/(i+"_"+tag+".json"))
                    assert meta["code"] == digest("matched_truth.py")
                paths[d,i,a] = 100*y
                runs.append(dict(panel=d, match=i, source=z["source"], arm=a, state=z["tensor"], **vals))
        def panel(a):
            return np.array([paths[d,i,a] for i in STARTS])
        def row(x):
            return limits(x.reshape(5,3,-1).mean(axis=(0,1)))
        for key in LARGE:
            for a in APPROACHES:
                before = panel(a)-panel("direct")
                after = panel(key+"_"+a)-panel(key)
                group = dict(panel=d, disclosure=key, approach=a)
                delta = after-before
                for q,mat in [("baseline",before),("given",after),("interaction",delta),
                              ("direct_response",panel(key)-panel("direct")),
                              ("test_response",panel(key+"_"+a)-panel(a))]:
                    collect.append(dict(**group,comparison=q,**row(mat),
                                        positive=int(np.sum(mat[:,0]>0)),
                                        negative=int(np.sum(mat[:,0]<0))))
                if key in ("edits","full"):
                    print(d,key,a,*[round(row(x)["r1_pp"],4) for x in (before,after,delta)])
    csvout(out/"models.csv",runs)
    csvout(out/"comparisons.csv",collect)
    assert len(runs)==4*15*21 and len(collect)==4*6*2*5


if __name__=="__main__":
    verify(*sys.argv[1:])
