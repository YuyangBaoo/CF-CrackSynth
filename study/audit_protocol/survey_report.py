"""Verify both releases without a model or data-provider files.
Mode 'seal' reads the partial counts only. Mode 'audit' adds the separate
full-reference results after the public record of the restricted decisions.
"""

from pathlib import Path
import numpy as np
import sys, hashlib
from one_identity import load, save, digest
from survey_verify import replay, csvout, totals, PAIRS, sign
from survey_pair import expand

SETS = ("tunnel", "sz")
INDEX = [str(s) + "_" + str(j) for s in range(5) for j in range(3)]


def simple(folder, k, x):
    # Simpler valid control using the SAME total-count limits. Ignore the
    # interior of the interval and subtract the extremes of the hit counts.
    j = x["bounds"]["shared"]
    if j is None:
        return 0
    a, b = [expand(folder / (x[name] + ".npz")) for name in ("first", "second")]
    L, U = j["negative_min"], j["negative_max"]
    return int(a.exact(L) > b.exact(U)) - int(a.exact(U) < b.exact(L))


def score(r, folder, record):
    x = record["comparisons"][r["test"]]
    r["hit_control"] = simple(folder, r["test"], x)
    # A margin is optional. It is expressed in recall percentage points.
    r["adopt"] = int(r["decision"] == 1)
    r["half_point"] = int(r["lo"] is not None and r["lo"] > 0.5) - int(
        r["hi"] is not None and r["hi"] < -0.5
    )
    if "reference" in r:
        r["strategy_pp"] = r["delta"] * r["adopt"]
        r["regret_pp"] = max(0.0, r["delta"]) - r["strategy_pp"]
        r["detect_drop"] = int(r["delta"] < 0 and r["decision"] == -1)
    return r


def read(full, scope, panel):
    if not full:
        return None
    # Compact release or folders of full reference receipts.
    if isinstance(full, dict):
        return full[scope][panel]
    dest = Path(full) / scope / panel
    records = {}
    for s in INDEX:
        for arm in (
            {v for pair in PAIRS.values() for v in pair} if scope == "all" else PAIRS["direct"]
        ):
            key = s + "_" + arm
            item = load(dest / (key + ".json"))
            fields = {
                a: item["model"][a] for a in ["tensor", "source", "seed", "arm", "scope", "logits"]
            }
            vals = dict(
                model=fields,
                N=item["N"],
                P=item["P"],
                identity=item["identity"],
                cuts={"0.01": {"r": item["cuts"]["0.01"]["r"]}},
                ap=item["ap"]["ap16"],
            )
            records[key] = vals
    return records


def report(root, out, full=None):
    root = Path(root)
    target = Path(out)
    target.mkdir(exist_ok=False, parents=True)
    if full and Path(full).is_file():
        full = load(full)
    results = []
    partial = []
    compact = {k: {} for k in ["all", "inspect", "later"]}
    hashes = {}
    for d in SETS:
        base = root / d
        cost = load(base / "cumulative.json")
        assert (cost["sources"], cost["seeds"]) == ("01234", "012") and set(cost["names"]) == set(
            PAIRS
        )
        assert (
            cost["panel"]["collection"] == d
            and cost["panel"]["sample"]["mode"] == "uniform native addresses"
        )
        assert cost["panel"]["sample"]["draws"] == cost["partition"]["sample"]["draws"] == 2048
        assert [p.parent.name for p in sorted(base.glob("*_*/result.json"))] == INDEX
        for scope in compact:
            compact[scope][d] = read(full, scope, d)
        for m in INDEX:
            folder = base / m
            f = load(folder / "result.json")
            assert cost["panel"] == f["panel"]
            values = replay(folder, d, compact["all"][d])
            for r in values:
                results.append(score(r, folder, f))
            before = folder / "inspect"
            rec = load(before / "result.json")
            assert rec["partition"] == cost["partition"] and len(rec["records"]) == 2
            assert rec["panel"]["sample"] == rec["partition"]["sample"]
            [r] = replay(before, d, compact["inspect"][d], strict=False)
            assert all(
                rec["records"][k]["tensor"] == f["records"][k]["tensor"] for k in rec["records"]
            )
            score(r, before, rec)
            if full:
                a, b = (compact["later"][d][m + "_" + k] for k in PAIRS["direct"])
                assert a["P"] == b["P"] and a["N"] == b["N"]
                raw = 100 * (a["cuts"]["0.01"]["r"] - b["cuts"]["0.01"]["r"])
                r.update(
                    next_pp=raw,
                    next_sign=sign(raw),
                    next_strategy_pp=r["adopt"] * raw,
                    next_regret_pp=max(0.0, raw) - r["adopt"] * raw,
                )
                for k, v in zip(PAIRS["direct"], (a, b)):
                    mid = m + "_" + k
                    c = compact["all"][d][mid]
                    p = compact["inspect"][d][mid]
                    assert all(v[a] + p[a] == c[a] for a in ("N", "P"))
                    assert v["model"]["tensor"] == p["model"]["tensor"] == c["model"]["tensor"]
            partial.append(r)
        for path in sorted(base.rglob("*")):
            if path.is_file():
                assert path.suffix in (".json", ".npz")
                hashes[path.relative_to(root).as_posix()] = digest(path)
        print(d, len(hashes), "receipts", flush=True)
    save(target / "receipts.json", hashes)
    if full:
        save(target / "reference.json", compact)
    for name, values in [("full", results), ("inspect", partial)]:
        csvout(target / (name + ".csv"), values)
        series = totals(values)
        for r in series:
            if name == "inspect":
                r.pop("criterion", None)
            group = [v for v in values if (r["panel"], r["test"]) == (v["panel"], v["test"])]
            r["hits_decided"] = sum(z["hit_control"] != 0 for z in group)
            r["cert_margin"] = sum(z["half_point"] != 0 for z in group)
            if full:
                r["hits_correct"] = sum(
                    z["hit_control"] != 0 and z["hit_control"] == z["reference"] for z in group
                )
                r["adopt_pp"] = float(np.mean([v["strategy_pp"] for v in group]))
                r["regret_pp"] = float(np.mean([v["regret_pp"] for v in group]))
                r["losses"] = sum(z["delta"] < 0 for z in group)
                r["losses_called"] = sum(z["detect_drop"] for z in group)
                if name == "inspect":
                    r["later_pp"] = float(np.mean([v["next_pp"] for v in group]))
                    r["later_strategy"] = float(np.mean([v["next_strategy_pp"] for v in group]))
                    r["later_regret"] = float(np.mean([v["next_regret_pp"] for v in group]))
                    r["later_errors"] = sum(
                        z["decision"] != 0 and z["decision"] != z["next_sign"] for z in group
                    )
            if r["test"] == "direct":
                print(name, r, flush=True)
        csvout(target / (name + "_summary.csv"), series)
    assert len(results) == 180 and len(partial) == 30


if __name__ == "__main__":
    task = sys.argv[1]
    if task == "seal":
        assert len(sys.argv) == 4
    elif task == "audit":
        assert len(sys.argv) == 5
    else:
        raise ValueError(task)
    report(*sys.argv[2:])
