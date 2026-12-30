"""Summarize deletion, sorting and per-camera checks. Original score hashes must match."""

from pathlib import Path
import json, sys, math, argparse
import numpy as np
import field_values as vf
from paired_history import load, save, hashfile, savecsv, close
from omit_photos import contrast


def report(checks, base, data, out):
    out.mkdir(parents=True, exist_ok=True)
    rec = load(data / "scoring.json")
    observed = {}
    exact = []
    perarm = {}
    one = []
    for d in vf.MAIN:
        blocks = {}
        for a in vf.PRINCIPAL:
            rows = []
            for sid in range(5):
                for seed in range(3):
                    key = f"{sid}_{seed}_{a}"
                    f = checks / "removal" / "common" / d / (key + ".npz")
                    t = load(base / "common" / d / (key + ".json"))
                    assert t["identity"] == rec["test"][d]["manifest"]
                    assert t["model"]["locked"] == hashfile(data / "scoring.json")
                    with np.load(f, allow_pickle=False) as ar:
                        q = {k: ar[k] for k in ar.files}
                    assert str(q["hash"]) == t["model"]["logits"]
                    close(q["loo"][0], t["cuts"]["0.01"]["r"])
                    assert len(q["loo"]) == rec["test"][d]["n"] + 1
                    assert q["P"].sum() == t["P"] and q["N"].sum() == t["N"]
                    assert t["ap"]["lower"] - 1e-10 <= q["ap_raw"] <= t["ap"]["upper"] + 1.0e-10
                    rows.append(q)
                    exact.append(
                        dict(
                            dataset=d,
                            arm=a,
                            source=sid,
                            seed=seed,
                            tensor=t["model"]["tensor"],
                            exact=float(q["ap_raw"]),
                            ap16=t["ap"]["ap16"],
                            lower=t["ap"]["lower"],
                            upper=t["ap"]["upper"],
                            difference=float(q["ap_raw"]) - t["ap"]["ap16"],
                        )
                    )
            blocks[a] = rows
            avg = np.mean([r["loo"] for r in rows], axis=0)
            perarm[d + "/" + a] = dict(
                mean_exact_ap=float(np.mean([r["ap_raw"] for r in rows])),
                point=float(avg[0]),
                minimum=float(avg[1:].min()),
                maximum=float(avg[1:].max()),
            )
        for a in vf.PRINCIPAL[1:]:
            x, y = blocks["union"], blocks[a]
            diff = np.mean([q["loo"] for q in x], axis=0) - np.mean([q["loo"] for q in y], axis=0)
            for i, v in enumerate(diff):
                one.append(dict(dataset=d, comparator=a, omission=i - 1, delta=float(v)))
            for k in list(x[0]["budgets"]):
                c = contrast(x, y, int(k))
                close(c["point"], diff[0])
                close(c["min_one"], diff[1:].min())
                close(c["max_one"], diff[1:].max())
                observed[d + "/" + a + "/" + str(k)] = c
    for a in vf.PRINCIPAL[1:]:
        for rank in ("one", "pct1", "pct5"):
            terms = []
            for d in vf.MAIN:
                n = rec["test"][d]["n"]
                k = {"one": 1, "pct1": math.ceil(n / 100), "pct5": math.ceil(n / 20)}[rank]
                terms.append(observed[d + "/" + a + "/" + str(k)])
            combined = {
                k: float(np.mean([t[k] for t in terms]))
                for k in ("point", "min_one", "max_one", "outer_low", "outer_high")
            }
            combined["counts"] = [t["at_most"] for t in terms]
            observed["both/" + a + "/" + rank] = combined
    savecsv(out / "raw_ap.csv", exact)
    savecsv(out / "leave_one_photo.csv", one)
    save(out / "removal.json", observed)
    save(out / "raw_ranking.json", perarm)
    print("max AP absolute change", max(abs(v["difference"]) for v in exact))
    for k, v in observed.items():
        if k.startswith("both/"):
            print(
                k,
                "pp",
                *[
                    round(v[f] * 100, 4)
                    for f in ("point", "min_one", "max_one", "outer_low", "outer_high")
                ],
            )


def cameras(checks, base, data, out, scopes):
    out.mkdir(parents=True, exist_ok=True)
    designs = load(data / "scoring.json")
    rows = []
    means = []
    for scope in scopes:
        directory = checks / "camera" / scope / "lsu"
        for arm in vf.TRAITS[scope]:
            keys = (
                [f"{a}_{b}_{arm}" for a in range(5) for b in range(3)]
                if arm != "original"
                else ["original"]
            )
            buckets = {}
            for key in keys:
                t = load(base / scope / "lsu" / (key + ".json"))
                assert t["identity"] == designs["test"]["lsu"]["manifest"] and t["model"][
                    "locked"
                ] == hashfile(data / "scoring.json")
                v = load(directory / (key + ".json"))
                assert v["id"] == t["model"]["logits"] and v["tensor"] == t["model"]["tensor"]
                assert (
                    sum(q["operating"]["tp"] for q in v["camera"].values()) == t["operating"]["tp"]
                )
                for name, report in v["camera"].items():
                    op = report["operating"]
                    assert t["model"]["cut"] == op["threshold"]
                    values = dict(
                        **vf.points("", report),
                        precision=op["precision"],
                        recall=op["recall"],
                        fpr=op["fpr"],
                        dice=op["dice_micro"],
                        photo_dice=op["dice_positive"],
                        queue10=report["queue"]["0.1"]["hit_fraction"],
                    )
                    rows.append(
                        dict(
                            scope=scope,
                            arm=arm,
                            key=key,
                            camera=name,
                            n=op["nonempty_reference"],
                            **values,
                        )
                    )
                    buckets.setdefault(name, []).append(values)
            for name, r in buckets.items():
                assert len(r) == len(keys)
                v = {
                    k: float(np.mean([a[k] for a in r]))
                    if all(a[k] is not None for a in r)
                    else None
                    for k in r[0]
                }
                means.append(dict(scope=scope, arm=arm, camera=name, fits=len(r), **v))
    savecsv(out / "sensors.csv", means)
    savecsv(out / "camera_runs.csv", rows)
    print("Camera fits", len(rows), "summaries", len(means))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ["checks", "base", "data", "out"]:
        ap.add_argument(k, type=Path)
    ap.add_argument("--camera", default="")
    ap.add_argument("--drop", action="store_true")
    a = ap.parse_args()
    if a.drop:
        report(a.checks, a.base, a.data, a.out)
    if a.camera:
        cameras(a.checks, a.base, a.data, a.out, a.camera.split(","))
