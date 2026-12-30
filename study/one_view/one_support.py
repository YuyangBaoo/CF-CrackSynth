"""Predeclared descriptive source sensitivity and deterministic case selection.
The primary decision is calculated separately by one_result.py. Scores in fractions.
"""

from pathlib import Path
import sys, numpy as np, json
from one_identity import digest, load, save, CODES
import field_values as fv
from one_result import load_arm, savecsv


def illustrate(ids, g, a, b):
    pos = a.g
    z = a.hit - b.hit
    assert z.shape == (15, len(ids)) and np.array_equal(a.g, b.g)
    records = []
    examples = {}
    for j, uid in enumerate(ids):
        if pos[j] == 0:
            continue
        changes = z[:, j] / pos[j]
        v = float(z[:, j].mean() / pos[j])
        k = int(np.argmin(np.abs(changes - v)))
        rec = dict(
            uid=uid,
            unit=g,
            positive=int(pos[j]),
            delta=v,
            source_index=k // 3,
            seed=k % 3,
            method=a.rows[k]["key"],
            control=b.rows[k]["key"],
            run_delta=float(changes[k]),
            method_tp=float(a.hit[k, j]),
            control_tp=float(b.hit[k, j]),
            method_fp=float(a.fp[k, j]),
            control_fp=float(b.fp[k, j]),
        )
        records.append(rec)
    for sign, label in [(1, "gain"), (-1, "loss")]:
        pool = sorted(
            [x for x in records if x["delta"] * sign > 0], key=lambda x: (x["delta"], x["uid"])
        )
        examples[label] = dict(n=len(pool), case=pool[(len(pool) - 1) // 2] if pool else None)
    examples["ties"] = sum(r["delta"] == 0 for r in records)
    return examples, records


def source_check(z, g, index):
    assert z.shape == (15, 10001) and index.shape == (10000, 5)
    v = z.reshape(5, 3, -1).mean(1)
    starts = np.take_along_axis(v[:, 1:].T, index, axis=1).mean(1)
    good = starts[np.isfinite(starts)]
    lo, hi = np.quantile(good, [0.025, 0.975], method="linear")
    report = dict(
        draw_stream=CODES[g] + 1000,
        usable=len(good),
        point=float(v[:, 0].mean()),
        sources=v[:, 0].tolist(),
        seed=z[:, 0].reshape(5, 3).mean(0).tolist(),
        omit_source=((v[:, 0].sum() - v[:, 0]) / 4).tolist(),
        lo=float(lo),
        hi=float(hi),
    )
    return report


def main(root, home, dest, plan_hash, roster_hash, cohorts="concrete,distress"):
    root, home, dest = map(Path, (root, home, dest))
    assert digest("one_lock.json") == plan_hash and digest(home / "roster.json") == roster_hash
    plan = load("one_lock.json")
    roster = load(home / "roster.json")
    for f in ["one_states.json", "one_result.py", "field_values.py"]:
        assert digest(f) == plan["files"][f]
    assert digest("models.json") == plan["prior"]["models"]
    assert digest("scoring.json") == plan["prior"]["evaluation"]
    assert roster["planned"] == plan_hash
    fv.SEED.update(CODES)
    fv.MAIN = (*fv.MAIN, *CODES)
    catalog = {"single": load("one_states.json"), "common": load("models.json")["common"]}
    records = {}
    summary = {}
    cases = {}
    dest.mkdir(exist_ok=False)
    for g in cohorts.split(","):
        assert g in CODES and digest(home / g / "manifest.json") == roster["test"][g]["manifest"]
        manifest = load(home / g / "manifest.json")
        ids = manifest["ids"]
        assert ids == manifest["groups"] == sorted(set(ids))
        arms = plan["rules"]["arms"]
        a, b, c = [
            load_arm(root, g, mode, catalog[mode.split("/")[0]], roster, plan, roster_hash, records)
            for mode in arms
        ]
        index = np.random.Generator(np.random.PCG64(CODES[g] + 1000)).integers(0, 5, (10000, 5))
        for key, cmp in zip(arms[1:], (b, c)):
            d, z = fv.delta(a, cmp, g)
            e = source_check(z, g, index)
            fv.close(e["point"], d["point"])
            summary[g + "/" + key] = dict(counts=d, sensitivity=e)
            print(
                g,
                key,
                *[round(e[v] * 100, 3) for v in ("point", "lo", "hi")],
                np.round(np.array(e["omit_source"]) * 100, 3),
            )
        cases[g], rows = illustrate(ids, g, a, b)
        savecsv(dest / (g + "_candidates.csv"), rows)
        print(g, cases[g]["gain"]["n"], cases[g]["loss"]["n"], cases[g]["ties"])
    save(dest / "selected.json", cases)
    save(dest / "sources.json", summary)
    save(dest / "evidence.json", dict(plan=plan_hash, roster=roster_hash, signatures=records))


if __name__ == "__main__":
    main(*sys.argv[1:])
