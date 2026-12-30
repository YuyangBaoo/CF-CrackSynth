"""Independent, CPU-only replay from the censored count curves and later full-map receipts.
All percentages are in percentage points. These are fixed-inventory comparisons.
Any full-map queries are made only when a reference file is explicitly supplied.
"""

from pathlib import Path
import sys, argparse, json, csv
from fractions import Fraction
import numpy as np
from rank_envelope import verdict
from one_identity import load, digest, save
from survey_pair import expand, estimates

PAIRS = {
    "direct": ("union", "direct"),
    "shuffle": ("union", "union_shuffle"),
    "hard": ("union", "H"),
    "confidence": ("union", "union_self"),
    "single": ("one_conf", "one_direct"),
    "replacement": ("one_conf", "union"),
}


def sign(v):
    return int(v > 0) - int(v < 0)


def csvout(path, rows):
    assert len(rows)
    with Path(path).open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def match(j, y, details):
    meta = y["model"]
    assert y["identity"] == details["manifest"] and y["N"] + y["P"] == details["population"]
    assert (j["scores"], j["N"]) == (meta["logits"], details["population"])
    assert all(j[k] == meta[k] for k in ("tensor", "source", "seed", "arm", "scope"))


def extract(roots, d, rec):
    entries = []
    for item in rec["records"].values():
        k, scope = item["key"], item["scope"]
        found = False
        for root in roots:
            p = Path(root) / scope / d / (k + ".json")
            if p.exists():
                q = load(p)
                match(item, q, rec["panel"])
                r = q["cuts"]["0.01"]
                out = dict(
                    model={
                        a: q["model"][a]
                        for a in ["tensor", "source", "seed", "arm", "scope", "logits"]
                    },
                    N=q["N"],
                    P=q["P"],
                    identity=q["identity"],
                    cuts={"0.01": {"r": r["r"]}},
                    ap=q["ap"]["ap16"],
                )
                entries.append((k, out))
                found = True
                break
        if not found:
            raise FileNotFoundError((d, k))
    return dict(entries)


def close(x, y):
    if isinstance(x, dict):
        assert x.keys() == y.keys()
        for k in x:
            close(x[k], y[k])
    elif isinstance(x, float):
        assert abs(x - y) < 2e-14
    else:
        assert x == y


def replay(folder, name, full, strict=True):
    entry = load(folder / "result.json")
    m = folder.parent.name if folder.name == "inspect" else folder.name
    g = entry["panel"]
    assert m == entry["match"] and g["collection"] == name
    N = g["population"]
    if strict:
        assert g["sample"]["draws"] == 2048
        assert set(PAIRS) == set(entry["comparisons"]) and len(entry["records"]) == 7
    curves = {}
    truth = {}
    for k, meta in entry["records"].items():
        assert (
            k == m + "_" + meta["arm"] and N == meta["N"] and meta == load(folder / (k + ".json"))
        )
        f = folder / (k + ".npz")
        assert digest(f) == meta["curve"]
        c = expand(f)
        assert (int(c.n[-1]), int(c.p[-1])) == (meta["known_neg"], meta["known_pos"])
        curves[k] = c
        if full is not None:
            v = full[k]
            match(meta, v, g)
            B = int(v["N"])
            z = c.exact(B) / v["P"]
            assert abs(float(z) - v["cuts"]["0.01"]["r"]) < 1e-11, (k, z, v["cuts"]["0.01"]["r"])
            truth[k] = z
    if full is not None:
        assert len(set((full[k]["N"], full[k]["P"]) for k in curves)) == 1
    values = []
    for k, x in sorted(entry["comparisons"].items()):
        a, b = (m + "_" + r for r in PAIRS[k])
        assert (a, b, N) == (x["first"], x["second"], x["N"])
        assert g["sample"] == x["probe"]
        u, v = x["tail"], x["with_probes"]
        for cx in [u, v]:
            assert cx["area"] == cx["known_neg"] + cx["known_pos"] <= N
            assert cx["pixel_share"] == cx["area"] / N
            assert cx["tile16_share"] == cx["tile16"] / (g["samples"] * 256)
            assert all(
                cx[t] >= max(entry["records"][who][t] for who in (a, b))
                for t in ("known_neg", "known_pos")
            )
        assert v["known_neg"] >= u["known_neg"] and v["known_pos"] >= u["known_pos"]
        out = estimates(curves[a], curves[b], N, u, v, g["sample"], 0.025)
        close(out, x["bounds"])
        bare, shared = out["bare"], out["shared"]
        if bare is None:
            raise ValueError("Survey has no admissible denominator")
        cert = out["direction"]
        fixed = sign(entry["records"][a]["fixed_area_hit"] - entry["records"][b]["fixed_area_hit"])
        assert fixed == x["area_proxy"]
        # Treat all unread sites as background. Uses the same observations.
        top = min(N - 1, N - v["known_pos"])
        fill = sign(curves[a].exact(top) - curves[b].exact(top))
        point = int(round(N * g["sample"]["negative"] / g["sample"]["draws"]))
        plugin = min(top, max(1, v["known_neg"], point))
        practical = sign(curves[a].exact(plugin) - curves[b].exact(plugin))
        r = dict(
            panel=name,
            match=m,
            test=k,
            source=entry["records"][a]["source"],
            seed=entry["records"][a]["seed"],
            photos=g["samples"],
            valid=N,
            queried=v["area"],
            pixels_pct=v["pixel_share"] * 100,
            tail_pct=u["pixel_share"] * 100,
            tile16_pct=v["tile16_share"] * 100,
            touched=v["photos"],
            neg_sample=g["sample"]["negative"],
            known_pos=v["known_pos"],
            known_neg=v["known_neg"],
            bare=out["tail_direction"],
            all_seen=out["all_known_direction"],
            separate=out["separate_direction"],
            decision=cert,
            area_sign=fixed,
            unread_as_negative=fill,
            plug_in=practical,
            bare_lo=bare["lo"] * 100,
            bare_hi=bare["hi"] * 100,
            lo=None,
            hi=None,
            sep_lo=None,
            sep_hi=None,
        )
        if shared:
            assert (
                shared["separate_lo"]
                <= shared["lo"] + 2.1e-6 / (N - shared["negative_max"]) + 1e-15
            )
            assert (
                shared["separate_hi"]
                >= shared["hi"] - 2.1e-6 / (N - shared["negative_max"]) - 1e-15
            )
            r.update(
                lo=shared["lo"] * 100,
                hi=shared["hi"] * 100,
                sep_lo=shared["separate_lo"] * 100,
                sep_hi=shared["separate_hi"] * 100,
            )
        if full is not None:
            delta = truth[a] - truth[b]
            assert B >= v["known_neg"] and N - B >= v["known_pos"]
            assert bare["lo"] <= float(delta) <= bare["hi"]
            hit = out["negative_lower"] <= B <= out["negative_upper"]
            cover = bool(shared and shared["lo"] <= float(delta) <= shared["hi"])
            if hit:
                assert cover
            winner = sign(delta)
            r.update(
                positives=N - B,
                r_first=float(truth[a]) * 100,
                r_second=float(truth[b]) * 100,
                delta=float(delta) * 100,
                reference=winner,
                prevalence_in=int(hit),
                covered=int(cover),
                correct=int(cert != 0 and cert == winner),
                error=int(cert != 0 and cert != winner),
                within=int(20 * v["area"] <= N),
            )
        values.append(r)
    return values


def totals(rows):
    out = []
    for d, k in sorted({(r["panel"], r["test"]) for r in rows}):
        group = [r for r in rows if (r["panel"], r["test"]) == (d, k)]

        def arr(key):
            return np.array([v[key] for v in group])

        def num(z):
            return int(np.count_nonzero(z))

        a = arr("decision")
        r = dict(
            panel=d,
            test=k,
            n=len(group),
            tail=num(arr("bare")),
            all_known=num(arr("all_seen")),
            sep=num(arr("separate")),
            resolved=num(a),
            gain=num(a > 0),
            loss=num(a < 0),
            abstain=num(a == 0),
            pixel_median=float(np.median(arr("pixels_pct"))),
            pixel_max=float(np.max(arr("pixels_pct"))),
            tiles_median=float(np.median(arr("tile16_pct"))),
            photos_median=float(np.median(arr("touched"))),
        )
        if all(j["lo"] is not None for j in group):
            r["width_shared"] = float(np.median(arr("hi") - arr("lo")))
            r["width_separate"] = float(np.median(arr("sep_hi") - arr("sep_lo")))
        else:
            r.update(width_shared=None, width_separate=None)
        if "reference" in group[0]:
            b = arr("reference")
            r.update(
                correct=num(arr("correct")),
                errors=num(arr("error")),
                covered=num(arr("covered")),
                count_hit=num(arr("prevalence_in")),
                under5=num(arr("within")),
                ok5=num(arr("correct") * arr("within")),
                delta_avg=float(np.mean(arr("delta"))),
                favours=num(b > 0),
            )
            for f in ["separate", "area_sign", "unread_as_negative", "plug_in"]:
                r[f + "_errors"] = num((arr(f) != 0) & (arr(f) != b))
                r[f + "_ok"] = num((arr(f) != 0) & (arr(f) == b))
            if len(group) == 15 and k == "direct":
                r["criterion"] = int(r["ok5"] >= 12 and r["errors"] == 0 and r["covered"] == 15)
            else:
                r["criterion"] = None
        out.append(r)
    return out


def main(args):
    root = Path(args.root)
    output = Path(args.out)
    names = args.panels.split(",")
    dataset = {}
    if args.reference:
        dataset = load(args.reference)
    results = []
    output.mkdir(parents=True, exist_ok=False)
    for d in names:
        files = sorted((root / d).glob("*_*/result.json"))
        assert files
        if not args.pilot:
            assert [p.parent.name for p in files] == [
                f"{s}_{i}" for s in range(5) for i in range(3)
            ]
        panel = load(files[0])["panel"]
        for f in files:
            r = load(f)
            assert r["panel"] == panel
            if args.sources:
                assert not args.reference
                dataset.setdefault(d, {}).update(extract(args.sources, d, r))
            results.extend(replay(f.parent, d, dataset.get(d)))
        print("verified", d, len(files), "matches", bool(dataset), flush=True)
    if args.sources:
        save(output / "reference.json", dataset)
    csvout(output / "decisions.csv", results)
    summary = totals(results)
    csvout(output / "summary.csv", summary)
    for r in summary:
        if r["test"] == "direct":
            print(r)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("panels")
    p.add_argument("out")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--sources", nargs="+")
    p.add_argument("--reference")
    main(p.parse_args())
