"""Verify per-photograph counts and frozen identities for annotation-free flagging checks."""

from pathlib import Path
import sys, json, csv
import numpy as np
from area_budget import ARMS
from paired_history import load, save, savecsv, hashfile, div, close


def getone(root, previous, g, s, key):
    path = root / s / g / (key + ".json")
    fixed = path.with_suffix(".cuts.json")
    base = previous / s / g / (key + ".json")
    previous_npz = base.with_suffix(".npz")
    earlier = load(base)
    conf = load(fixed)
    scores = load(path)
    assert (
        hashfile("area_budget.py") == scores["implementation"] and hashfile(base) == scores["base"]
    )
    assert hashfile(fixed) == scores["cuts"] and hashfile(previous_npz) == earlier["rows_sha256"]
    assert conf["method"] == key and conf["panel"] == earlier["identity"]
    assert (
        earlier["model"]["tensor"] == conf["tensor"]
        and earlier["model"]["logits"] == conf["logits"]
    )
    assert earlier["model"]["collection"] == g and earlier["model"]["scope"] == s
    area, valid, p = [np.asarray(scores[k], np.int64) for k in ("area", "valid", "positive")]
    assert np.all((p >= 0) & (p <= valid) & (valid <= area) & (area > 0))
    n = valid - p
    with np.load(previous_npz, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["pos"], p)
        np.testing.assert_array_equal(z["neg"], n)
    assert int(p.sum()) == earlier["P"] and int(n.sum()) == earlier["N"]
    policies = ["area"] if key == "original" else ["area", "source"]
    assert set(conf["sign"]) == set(scores["counts"]) == set(policies)
    for policy in policies:
        r = conf["sign"][policy]
        t = r["level"]
        marked = np.asarray(r["flagged"], np.int64)
        h, b = np.asarray(scores["counts"][policy], np.int64).T
        assert np.all(
            (h >= 0) & (b >= 0) & (h <= p) & (b <= n) & (h + b <= marked) & (marked <= area)
        )
        assert np.all((marked - h - b) <= (area - valid))
        assert 0 <= t["used"] <= t["cap"] == t["total"] // 100
        assert t["slack"] == t["cap"] - t["used"] < t["tied"]
        if policy == "area":
            assert t["total"] == area.sum() and t["used"] == marked.sum()
        else:
            assert t["validation"] == earlier["model"]["calibration"]
        yield dict(
            group=g,
            scope=s,
            arm=earlier["model"]["arm"],
            policy=policy,
            key=key,
            manifest=conf["panel"],
            source=earlier["model"]["source"],
            level=t["greater_than"],
            slack=t["slack"],
            achieved=t["used"] / t["total"],
            total=int(area.sum()),
            valid=int(valid.sum()),
            marked=int(marked.sum()),
            tp=int(h.sum()),
            fp=int(b.sum()),
            ignored=int(marked.sum() - h.sum() - b.sum()),
            true=int(p.sum()),
            negative=int(n.sum()),
            flagged=marked.sum() / area.sum(),
            precision=div(h.sum(), (h + b).sum()),
            recall=div(h.sum(), p.sum()),
            fpr=div(b.sum(), n.sum()),
            photo_recall=float((h[p > 0] / p[p > 0]).mean()),
            empty_alarms=int(((p == 0) & (b > 0)).sum()),
            file=hashfile(path),
            fixed=hashfile(fixed),
        )


def process(path, earlier, reduction, out, groups):
    path = Path(path)
    dest = Path(out)
    dest.mkdir(exist_ok=False)
    rows = []
    means = []
    seen = {}
    for g in groups.split(","):
        fit_records = {}
        for scope, arms in ARMS.items():
            previous = Path(reduction if g == "concrete" or scope == "single" else earlier)
            for arm in arms:
                keys = (
                    [f"{i}_{j}_{arm}" for i in range(5) for j in range(3)]
                    if arm != "original"
                    else ["original"]
                )
                parts = [x for k in keys for x in getone(path, previous, g, scope, k)]
                rows += parts
                for policy in ["area"] if arm == "original" else ["area", "source"]:
                    t = [r for r in parts if r["policy"] == policy]
                    assert len(t) == len(keys)
                    metrics = {}
                    for m in [
                        "level",
                        "slack",
                        "achieved",
                        "flagged",
                        "precision",
                        "recall",
                        "fpr",
                        "photo_recall",
                        "empty_alarms",
                        "ignored",
                    ]:
                        v = [r[m] for r in t if r[m] is not None]
                        metrics[m] = float(np.mean(v)) if len(v) == len(t) else None
                        if m == "precision":
                            metrics["n_precision"] = len(v)
                    means.append(
                        dict(group=g, scope=scope, arm=arm, policy=policy, n=len(t), **metrics)
                    )
                    for row in t:
                        if policy == "source":
                            val = tuple(row[k] for k in ("level", "slack", "achieved"))
                            assert val == seen.setdefault((scope, row["key"]), val)
                        assert row["arm"] == arm
        for r in [
            m
            for m in means
            if m["group"] == g
            and m["arm"] in ("union", "direct", "one_conf", "one_direct", "original")
        ]:
            print(
                g,
                r["arm"],
                r["policy"],
                *[
                    round(100 * r[k], 3) if r[k] is not None else "-"
                    for k in ("flagged", "precision", "recall", "fpr")
                ],
            )
    savecsv(dest / "runs.csv", rows)
    savecsv(dest / "policies.csv", means)
    save(
        dest / "verification.json",
        dict(
            runs=len(rows),
            methods=len(means),
            records=hashfile(dest / "runs.csv"),
            estimates=hashfile(dest / "policies.csv"),
        ),
    )


if __name__ == "__main__":
    process(*sys.argv[1:])
