"""Assessment of the registered single-view question. Run on CPU, no model or photograph access.
Validate all count vectors, digests, thresholds, primary draws and paired contrasts.
"""

from pathlib import Path
import json, csv, sys, itertools
import numpy as np
import field_values as fv
from one_identity import load, digest, save, CODES, DOMAIN_SIZES
import group_summary


def decide(stack, rules, n):
    # A single collection, three methods, five source collections and three training schedules.
    assert stack.shape == (3, 5, 3, rules["draws"] + 1)
    mask = np.isfinite(stack[..., 1:]).all((0, 1, 2))
    enough = (
        n >= rules["retain_at_least"] * rules["n"]["concrete"]
        and mask.sum() >= rules["minimum_joint"]
    )
    out = dict(
        primary="concrete",
        retained=n,
        usable=int(mask.sum()),
        eligible=bool(enough),
        averages=stack[..., 0].mean((1, 2)).tolist(),
        contrasts={},
    )
    success = []
    for j, (name, bound) in enumerate(zip(rules["arms"][1:], rules["bounds"]), 1):
        z = stack[0] - stack[j]
        point = z[..., 0]
        values = z.mean((0, 1))[1:][mask]
        interval = (
            np.quantile(values, rules["percentiles"], method="linear").tolist()
            if len(values)
            else [None, None]
        )
        test = bool(interval[0] > bound) if enough else None
        record = dict(
            point=float(point.mean()),
            interval=interval,
            lower_rule=bound,
            pass_lower=test,
            by_source=point.mean(1).tolist(),
            by_seed=point.mean(0).tolist(),
            positive=int((point > 0).sum()),
            all_starts=point.tolist(),
        )
        if enough:
            record["crossed_stress"] = group_summary.central(group_summary.cross(z, True))
        out["contrasts"][name] = record
        success.append(test)
    out["pass_both_lower_limits"] = all(success) if enough else None
    out["reaches_size"] = (
        bool(out["contrasts"][rules["arms"][1]]["point"] > rules["larger_than"]) if enough else None
    )
    out["note"] = "These performance checks do not answer the separate resource targets."
    return out


def material(g, entry):
    return dict(
        n=entry["n"],
        native_pos=entry["pixels"],
        native_area=entry["native_pixels"],
        nonempty=entry["positive"],
    )


def load_arm(root, g, selector, index, rec, plan, roster_hash, records):
    scope, arm = selector.split("/")
    keys = (
        [f"{i}_{j}_{arm}" for i in range(5) for j in range(3)]
        if arm != "original"
        else ["original"]
    )
    folder = root / scope / g
    counts = material(g, rec["test"][g])
    rows = []
    boots = []
    hits = []
    fps = []
    for key in keys:
        row, boot, pos, h, fp = fv.read_one(
            folder, rec, records, roster_hash, scope, g, key, index[key], counts
        )
        rows.append(row)
        boots.append(boot)
        hits.append(h)
        fps.append(fp)
    return fv.Score(rows, np.stack(boots), pos, np.stack(hits), np.stack(fps))


def savecsv(path, items):
    with path.open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=items[0].keys())
        w.writeheader()
        w.writerows(items)


def run(root, home, dest, phase, plan_hash, roster_hash):
    root, home, dest = map(Path, (root, home, dest))
    assert phase in ("decision", "complete")
    assert digest("one_lock.json") == plan_hash and digest(home / "roster.json") == roster_hash
    plan = load("one_lock.json")
    assert digest(__file__) == plan["files"]["one_result.py"]
    assert all(digest(k) == plan["files"][k] for k in ("one_states.json", "one_identity.py"))
    assert all(
        digest(k + ".json") == plan["prior"][v]
        for k, v in [("models", "models"), ("scoring", "evaluation")]
    )
    roster = load(home / "roster.json")
    assert roster["planned"] == plan_hash
    old = load("scoring.json")
    model = load("models.json")
    fv.SEED = {**fv.SEED, **CODES}
    fv.MAIN = (*fv.MAIN, "concrete", "distress")
    specs = plan["rules"]
    assert specs["streams"] == CODES and specs["domain"] == "concrete"
    dest.mkdir(exist_ok=False)
    records = {}
    items = []
    means = []
    strata = []
    checks = {}
    miss = {}
    for g in ["concrete"] if phase == "decision" else list(CODES):
        assert digest(home / g / "manifest.json") == roster["test"][g]["manifest"]
        ix = load(home / g / "manifest.json")
        assert (
            ix["ids"] == ix["groups"] == sorted(set(ix["ids"]))
            and ix["n"] == roster["test"][g]["n"]
        )
        tables = {k: fv.catalog(k, g, model, old) for k in ["common", "strong", "mechanism"]}
        tables["single"] = load("one_states.json")
        arms = (
            specs["arms"]
            if phase == "decision"
            else sorted({f"{scope}/{r['arm']}" for scope, d in tables.items() for r in d.values()})
        )
        data = {}
        for selector in arms:
            scope, arm = selector.split("/")
            x = load_arm(root, g, selector, tables[scope], roster, plan, roster_hash, records)
            data[selector] = x
            items.extend(x.rows)
            v, missing = fv.describe(x.rows)
            if missing:
                miss[g + "/" + selector] = missing
            ci = fv.intervals(x.boot)
            fv.close(ci["point"], v["r1"])
            means.append(
                dict(
                    dataset=g,
                    scope=scope,
                    arm=arm,
                    fits=len(x.rows),
                    **v,
                    low=ci["low"],
                    high=ci["high"],
                    usable=ci["usable"],
                )
            )
            if len(x.rows) == 15:
                for i in range(5):
                    a, _ = fv.describe(x.rows[i * 3 : i * 3 + 3])
                    strata.append(
                        dict(dataset=g, scope=scope, arm=arm, source=x.rows[i * 3]["source"], **a)
                    )
        for method in ["single/one_conf", "common/union"]:
            for label in arms:
                if label == method:
                    continue
                key = f"{g}/{method} vs {label}"
                checks[key] = fv.delta(data[method], data[label], g)[0]
        if g == "concrete":
            test = np.stack([data[mode].boot.reshape(5, 3, -1) for mode in specs["arms"]])
            outcome = decide(test, specs, ix["n"])
            save(dest / "decision.json", outcome)
            print(
                outcome["averages"],
                outcome["pass_both_lower_limits"],
                outcome["reaches_size"],
                flush=True,
            )
    savecsv(dest / "runs.csv", items)
    savecsv(dest / "means.csv", means)
    savecsv(dest / "source.csv", strata)
    save(dest / "contrasts.json", checks)
    save(dest / "undefined.json", miss)
    save(dest / "identity.json", dict(plan=plan_hash, roster=roster_hash, records=records))
    print("checked", len(items), len(means), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
