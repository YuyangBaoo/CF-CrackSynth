"""Paired analyses on the diagnostic TUT experiments. All labels are existing masks.
All field panels below were previously used. The original protocols and decisions
are unchanged. Shared resamples reflect the photographs conditional on all fits.
"""

from pathlib import Path
from itertools import product
import csv
import sys
import numpy as np
from one_identity import digest, load, save
from survey_verify import csvout

ARMS = "direct union union_self full whole random entropy top edits ignore pseudo confirmed real".split()
PANELS = dict(bridge=918721, uk=918722, concrete=918731, distress=918732)
LARGE = ("full", "edits", "random", "whole", "top", "entropy")
STARTS = [str(i) + "_" + str(j) for i, j in product(range(5), range(3))]


def report(loc, out):
    lab = Path(loc)
    dest = Path(out)
    dest.mkdir(exist_ok=False, parents=True)
    fits = {}
    panel = {}
    rows = []
    checks = {}
    for idx in STARTS:
        for a in ARMS:
            key = idx + "_" + a
            f = lab / "trial_tiles" / "fit" / (key + ".json")
            r = load(f)
            assert (
                r["arm"] == a
                and int(idx[-1]) == r["seed"]
                and r["code"] == digest("tile_budget.py")
            )
            fits[idx, a] = r
            ref = fits[idx, "direct"]
            assert all(
                ref[t] == r[t] for t in ("production", "anchor", "source_digest", "carrier_digest")
            )
            q = r["queried"]
            assert q["labelled"] == (
                0
                if a in ("direct", "union", "union_self", "pseudo")
                else 64 * 65536
                if a == "full"
                else 3 * 65536
            )
            if a in ("ignore", "confirmed", "real"):
                assert q["ids"] == fits[idx, "edits"]["queried"]["ids"]
            assert (
                len(r["val"]) == 4
                and set(r["val"]) == set(ref["val"])
                and r["source"] not in r["val"]
            )
            row = dict(
                match=idx,
                source=r["source"],
                arm=a,
                seed=r["seed"],
                labelled=q["labelled"],
                native_recovered=q["exposed_native"] / q["total"],
                reuse_recovered=q["exposed_reuse"] / q["total_reuse"],
                photos=q["photographs"],
                overlap_with_top=q["overlap_top"] / 196608 if q["labelled"] == 196608 else None,
                val_r1=np.mean([v["r1"] for v in r["val"].values()]),
                val_ap=np.mean([v["ap"] for v in r["val"].values()]),
            )
            rec = digest(f)
            for d, s in PANELS.items():
                p = lab / "trial_fields" / d / (key + ".json")
                g = load(p)
                assert g["model"]["tensor"] == r["state"] and g["model"]["record"] == rec
                assert g["model"]["collection"] == d and g["model"]["arm"] == a
                assert g["model"]["cut"] == r["source_val"]["threshold"]
                assert g["draws"] == g["usable"] == 2000 and g["seed_resample"] == s
                identity = (g["identity"], g["P"], g["N"])
                assert checks.setdefault(d, identity) == identity
                fz = p.with_suffix(".npz")
                assert digest(fz) == g["rows_sha256"]
                with np.load(fz, allow_pickle=False) as z:
                    draw = z["draws"]
                assert len(draw) == 2001 and abs(draw[0] - g["cuts"]["0.01"]["r"]) < 1.0e-11
                assert np.isfinite(draw).all()
                panel[d, idx, a] = draw
                row[d + "_r1"] = draw[0]
                row[d + "_ap"] = g["ap"]["ap16"]
            rows.append(row)
    summary = []
    for a in ARMS:
        sel = [r for r in rows if r["arm"] == a]
        values = {"arm": a}
        for key in list(rows[0])[4:]:
            if any(x[key] is None for x in sel):
                values[key] = None
            else:
                values[key] = float(np.mean([v[key] for v in sel]))
        summary.append(values)
    pilot = load(lab / "trial_tiles" / "pilot.json")
    for a in ARMS:
        for metric in ("r1", "ap"):
            v = np.mean([r["val_" + metric] for r in rows if r["arm"] == a and r["seed"] == 0])
            assert abs(pilot["mean"][a][metric] - v) < 1.0e-10
    scores = []
    for d in PANELS:
        for a in ARMS:
            for b in ARMS:
                if a == b:
                    continue
                dif = np.stack([panel[d, s, a] - panel[d, s, b] for s in STARTS])
                effect = dif.mean(axis=0) * 100
                low, high = np.quantile(effect[1:], [0.025, 0.975])
                scores.append(
                    dict(
                        panel=d,
                        first=a,
                        second=b,
                        pp=effect[0],
                        lower=low,
                        upper=high,
                        positive=int((dif[:, 0] > 0).sum()),
                        n=len(dif),
                    )
                )
    csvout(dest / "per_fit.csv", rows)
    csvout(dest / "overall.csv", summary)
    csvout(dest / "contrasts.csv", scores)
    print(len(rows), "fits", len(panel), "transfers", len(scores), "contrasts", flush=True)


def matched(loc, out, tags, seeds, which):
    base = Path(loc)
    dst = Path(out)
    dst.mkdir(exist_ok=False, parents=True)
    rows = []
    for s in range(5):
        for seed in seeds:
            prefix = f"{s}_{seed}_"

            def get(a):
                return load(base / "trial_tiles" / "fit" / (prefix + a + ".json"))

            control = get("direct")
            for k in tags.split(","):
                x = get(k)
                for a in ("union", "union_self"):
                    left = get(a)
                    y = load(Path(which) / "fit" / (prefix + k + "_" + a + ".json"))
                    assert y["code"] == digest("matched_truth.py")
                    assert y["direct"] == digest(
                        base / "trial_tiles" / "fit" / (prefix + k + ".json")
                    )
                    assert x["queried"] == y["queried"]
                    assert all(
                        x[z] == y[z] == left[z] == control[z]
                        for z in ("production", "anchor", "source_digest", "carrier_digest")
                    )
                    for t in sorted(control["val"]):
                        before = 100 * (left["val"][t]["r1"] - control["val"][t]["r1"])
                        after = 100 * (y["val"][t]["r1"] - x["val"][t]["r1"])
                        rows.append(
                            dict(
                                source=s,
                                target=t,
                                seed=seed,
                                disclosure=k,
                                approach=a,
                                before=before,
                                after=after,
                                change=after - before,
                            )
                        )
    csvout(dst / "restoration.csv", rows)
    summary = []
    for k in tags.split(","):
        for a in ("union", "union_self"):
            group = [v for v in rows if v["disclosure"] == k and v["approach"] == a]
            assert len(group) == 20 * len(seeds)
            box = np.array([[v[t] for t in ("before", "after", "change")] for v in group]).reshape(
                5, len(seeds), 4, 3
            )
            avg = box.mean(axis=1).reshape(20, 3)
            m = avg.mean(axis=0)
            n = int(np.sum(np.sign(m[2]) * avg[:, 2] > 0))
            summary.append(
                dict(
                    disclosure=k, objective=a, unobserved=m[0], restored=m[1], delta=m[2], aligned=n
                )
            )
            print(a, k, *np.round(m, 4), n)
    csvout(dst / "summary.csv", summary)


if __name__ == "__main__":
    {"report": report, "matched": matched}[sys.argv[1]](*sys.argv[2:])
