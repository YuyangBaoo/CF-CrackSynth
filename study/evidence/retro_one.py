"""Check the one-view models on the earlier collections. Descriptive, not independent evidence for this reduction."""

from pathlib import Path
import numpy as np
import sys
import field_values as v
from paired_history import load, save, savecsv, hashfile


def family(path, g, name, index, design, records, digest, counts):
    scope, arm = name.split("/")
    y = None
    data = []
    boot = []
    hits = []
    fps = []
    for i in range(5):
        for j in range(3):
            k = f"{i}_{j}_{arm}"
            row, b, pos, h, fp = v.read_one(
                path / scope / g, design, records, digest, scope, g, k, index[scope][k], counts
            )
            if data:
                np.testing.assert_array_equal(pos, y)
            y = pos
            data.append(row)
            boot.append(b)
            hits.append(h)
            fps.append(fp)
    return v.Score(data, np.stack(boot), y, np.stack(hits), np.stack(fps))


def run(root, prior, output):
    root, prior, output = map(Path, (root, prior, output))
    output.mkdir(exist_ok=False)
    design = load("scoring.json")
    plan = load("one_lock.json")
    digest = hashfile("scoring.json")
    assert digest == plan["prior"]["evaluation"] and design["lock"] == hashfile("lock.json")
    assert hashfile("models.json") == design["models"] == plan["prior"]["models"]
    assert hashfile("one_states.json") == plan["files"]["one_states.json"]
    assert hashfile("field_values.py") == plan["files"]["field_values.py"]
    access = load("access.json")
    assert access["lock"] == design["lock"]
    records = {}
    comp = {}
    means = []
    fits = []
    results = {}
    by_source = []
    main_arms = [
        "single/one_conf",
        "single/one_direct",
        "common/union",
        "common/direct",
        "common/union_shuffle",
        "common/direct_screened",
    ]
    for g in v.ALL:
        index = {f: v.catalog(f, g, load("models.json"), design) for f in ("common", "mechanism")}
        index["single"] = load("one_states.json")
        arms = main_arms.copy()
        if g in v.MAIN:
            arms.append("mechanism/union_self")
        for name in arms:
            x = family(
                root if name.startswith("single/") else prior,
                g,
                name,
                index,
                design,
                records,
                digest,
                access["counts"][g],
            )
            results[g, name] = x
            fits.extend(x.rows)
            avg, missing = v.describe(x.rows)
            ci = v.intervals(x.boot)
            v.close(avg["r1"], ci["point"])
            assert not missing, missing
            means.append(
                dict(
                    dataset=g, method=name, **avg, lo=ci["low"], hi=ci["high"], usable=ci["usable"]
                )
            )
            for i in range(5):
                by_source.append(
                    dict(
                        dataset=g,
                        method=name,
                        source=x.rows[i * 3]["source"],
                        **v.describe(x.rows[i * 3 : (i + 1) * 3])[0],
                    )
                )
        for name in arms[1:]:
            info, _ = v.delta(results[g, arms[0]], results[g, name], g)
            comp[g + "/" + name] = info
            print(g, name, *(round(info[k] * 100, 4) for k in ("point", "by_photo")), info["wins"])
    for control in main_arms[1:] + ["mechanism/union_self"]:
        z = np.mean([results[g, arms[0]].boot - results[g, control].boot for g in v.MAIN], axis=0)
        ci = v.intervals(z)
        ci["by_source"] = z[:, 0].reshape(5, 3).mean(1).tolist()
        ci["by_seed"] = z[:, 0].reshape(5, 3).mean(0).tolist()
        comp["equal/" + control] = ci
        print("mean", control, *(round(ci[t] * 100, 4) for t in ["point", "low", "high"]))
    savecsv(output / "summary.csv", means)
    savecsv(output / "by_start.csv", fits)
    savecsv(output / "by_source.csv", by_source)
    save(output / "comparisons.json", comp)
    save(
        output / "check.json",
        dict(prospective=False, plan=hashfile("one_lock.json"), prior=digest, records=records),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
