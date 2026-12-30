"""Public check of per-photograph counts, ranking estimates and paired contrasts.
All intervals here are descriptive 95% intervals. Use the registered primary.py output
for the two decision intervals. Every input is a score record, with no private images.
"""

from __future__ import annotations
from dataclasses import dataclass
import csv, math, json, sys, hashlib, argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
import native_scores as ns
from paired_history import load, hashfile, save, savecsv, div, close

MAIN = ("bridge", "uk")
ALL = MAIN + ("nccd", "lsu")
SEED = dict(zip(ALL, range(918721, 918725)))
PRINCIPAL = ["union", "direct", "union_shuffle"]
COMMON = PRINCIPAL + ["source", "H", "v6_unlinked", "v6", "st", "replay", "direct_screened"]
MECH = ["union_self", "direct_kl", "union_local", "clean_bce", "clean_direct"]
DEST = PRINCIPAL + ["source", "H", "direct_screened", "replay"]
STRONG = PRINCIPAL + ["replay", "original"]
TRAITS = dict(common=COMMON, mechanism=MECH, strong=STRONG, adapt=DEST)
PAIRINGS = {
    "common": ("common", "union"),
    "adapt": ("adapt", "union"),
    "strong": ("strong", "union"),
    "mechanism": ("common", "union"),
}


def planned(group, scope, phase):
    if phase == "primary":
        return PRINCIPAL if group in MAIN and scope == "common" else []
    if scope == "adapt" and group not in ("bridge", "lsu"):
        return []
    if group in MAIN:
        return TRAITS[scope]
    if phase == "main":
        return []
    if scope == "mechanism":
        return []
    if scope == "strong":
        return STRONG if phase == "extended" else []
    return TRAITS[scope]


def catalog(scope, dataset, initial, inventory):
    if scope == "mechanism":
        return inventory["mechanism"]["models"]
    if scope == "adapt":
        return inventory["adapt"][dataset]["models"]
    if scope == "strong":
        r = initial["original"]
        return dict(
            initial["strong"],
            original=dict(
                view="rgb",
                tensor=r["tail"],
                cut=r["cut"],
                arm="original",
                source="csf",
                seed=None,
                checkpoint=r["checkpoint"],
            ),
        )
    return initial["common"]


def points(name, test):
    p, n = test["P"], test["N"]
    a = test["ap"]
    assert p > 0 and n > 0
    assert 0 <= a["lower"] <= a["ap16"] + 1.0e-14 and a["ap16"] <= a["upper"] + 1.0e-14 <= 1.0000001
    result = {
        name + "ap16": a["ap16"],
        name + "ap_lower": a["lower"],
        name + "ap_upper": a["upper"],
    }
    for key, label in [("0.005", "05"), ("0.01", "1"), ("0.02", "2")]:
        b = test["cuts"][key]
        m = b["tp"] + b["alpha"] * b["tied_p"]
        f = b["fp"] + b["alpha"] * b["tied_n"]
        assert 0 <= b["alpha"] <= 1 and b["tied_n"] > 0
        close(b["whole_fpr"], div(b["fp"], n))
        close(b["whole_r"], div(b["tp"], p))
        close(b["r"], m / p)
        close(b["prec"], m / (m + f))
        close(f / n, float(key))
        assert b["whole_fpr"] <= float(key) + 1.0e-13
        result[name + "r" + label] = b["r"]
        result[name + "p" + label] = b["prec"]
    c = test["cuts"]["0.01"]
    result[name + "whole_r"] = c["whole_r"]
    result[name + "whole_fpr"] = c["whole_fpr"]
    return result


def source_and_queue(r, obs, counts):
    p, n = r["P"], r["N"]
    g = obs["pos"]
    neg = obs["neg"]
    tp = obs["src_tp"]
    fp = obs["src_fp"]
    assert (g >= 0).all() and (neg >= 0).all() and (tp >= 0).all() and (fp >= 0).all()
    assert (tp <= g).all() and (fp <= neg).all()
    assert p == int(g.sum()) and n == int(neg.sum())
    a = r["operating"]
    x = int(tp.sum())
    y = int(fp.sum())
    assert x == a["tp"] and y == a["fp"] and x + y == a["predicted"] and p - x == a["fn"]
    assert a["threshold"] == r["model"]["cut"]
    nonempty = g > 0
    blank = ~nonempty
    den = g + tp + fp
    defined = den > 0

    def md(m):
        return float(np.mean(2.0 * tp[m] / den[m]))

    for k, v in dict(
        recall=x / p,
        precision=div(x, x + y),
        fpr=y / n,
        dice_micro=2 * x / (x + y + p),
        dice_macro=md(defined),
        dice_positive=md(nonempty),
        blank_fpr=div(fp[blank].sum(), neg[blank].sum()),
    ).items():
        close(v, a[k])
    assert a["undefined"] == int((~defined).sum())
    assert a["nonempty_reference"] == int(nonempty.sum()) == counts["nonempty"]
    assert a["empty_reference"] == int(blank.sum())
    assert a["blank_alarms"] == int((blank & (fp > 0)).sum())
    assert a["blank_at_least_eight_cells"] == int((blank & (obs["src_cells"] >= 8)).sum())
    scores = obs["grid_score"]
    best = obs["grid_pos"]
    assert (best <= g).all() and np.isfinite(scores).all()
    assert ((obs["grid_id"] >= 0) & (obs["grid_id"] < 256)).all()
    queue = {}
    for rate, code in [(0.05, "05"), (0.1, "10"), (0.2, "20")]:
        q = r["queue"][str(rate)]
        k = int(len(best) * rate)
        # Stable image order breaks ties. Independent scalar ordering for validation.
        keep = np.lexsort((np.arange(len(scores)), -scores))[:k]
        assert (
            q["k"] == k
            and q["hits"] == int((best[keep] > 0).sum())
            and q["blank"] == int(blank[keep].sum())
        )
        assert q["miss_local"] == k - q["blank"] - q["hits"]
        close(q["capture"], best[keep].sum() / p)
        close(q["hit_fraction"], q["hits"] / k)
        close(q["recall"], q["hits"] / counts["nonempty"])
        close(q["random_hit"], obs["random"].mean())
        for field in (
            "k",
            "hits",
            "hit_fraction",
            "blank",
            "miss_local",
            "recall",
            "capture",
            "random_hit",
        ):
            queue["queue" + code + "_" + field] = q[field]
    return dict(
        **{"op_" + k: v for k, v in a.items()},
        alarm=div(a["blank_alarms"], a["empty_reference"]),
        alarm8=div(a["blank_at_least_eight_cells"], a["empty_reference"]),
        **queue,
    )


def read_one(path, inventory, record, lock, scope, g, k, ref, counts):
    file = path / (k + ".json")
    r = load(file)
    m = r["model"]
    assert m["collection"] == g and m["scope"] == scope and m["locked"] == lock
    assert all(m[a] == b for a, b in ref.items()), k
    assert r["identity"] == inventory["test"][g]["manifest"] and r["seed_resample"] == SEED[g]
    draws = 10000 if g in MAIN else 0
    assert r["draws"] == draws
    if draws:
        assert r["groups"] == counts["n"]
    z = file.with_suffix(".npz")
    assert hashfile(z) == r["rows_sha256"]
    with np.load(z, allow_pickle=False) as data:
        obs = {v: data[v] for v in data.files}
    b = obs.pop("draws")
    assert b.shape == (draws + 1,) and np.isfinite(b[1:]).sum() == r["usable"]
    assert np.all((b[np.isfinite(b)] >= 0) & (b[np.isfinite(b)] <= 1))
    assert all(v.shape == (counts["n"],) for v in obs.values())
    assert r["P"] == counts["native_pos"] and r["N"] + r["P"] == counts["native_area"] - counts.get(
        "ignored", 0
    )
    for c in ("tp", "fp"):
        stop = r["cuts"]["0.01"]
        assert int(obs["whole_" + c].sum()) == stop[c]
        assert int(obs["tie_" + c].sum()) == stop["tied_" + ("p" if c == "tp" else "n")]
        np.testing.assert_allclose(
            obs["roc_" + c],
            obs["whole_" + c] + stop["alpha"] * obs["tie_" + c],
            atol=1.0e-9,
            rtol=1.0e-13,
        )
    close(obs["roc_tp"].sum() / r["P"], b[0])
    close(obs["roc_fp"].sum() / r["N"], 0.01)
    sig = hashlib.sha256(np.stack([obs["pos"], obs["neg"], obs["random"]]).tobytes()).hexdigest()
    assert record.setdefault(g, sig) == sig
    yes = obs["pos"] > 0
    out = points("", r)
    close(out["r1"], b[0])
    out["photo_r"] = float(np.mean(obs["roc_tp"][yes] / obs["pos"][yes]))
    out["photo_median_r"] = float(np.median(obs["roc_tp"][yes] / obs["pos"][yes]))
    out.update(source_and_queue(r, obs, counts))
    secondary = (
        points("area_", r["including_areal_cracks"])
        if g == "bridge"
        else {"area_" + k: None for k in points("", r)}
    )
    if g == "bridge":
        other = r["including_areal_cracks"]
        assert other["P"] == r["P"] + counts["ignored"] and other["N"] == r["N"]
    out.update(secondary)
    lead = dict(
        dataset=g,
        scope=scope,
        key=k,
        arm=m["arm"],
        source=m["source"],
        seed=m["seed"],
        tensor=m["tensor"],
        logits=m["logits"],
        n=len(yes),
        positive=r["P"],
        negative=r["N"],
    )
    return dict(**lead, **out), b, obs["pos"], obs["roc_tp"], obs["roc_fp"]


def describe(values):
    keys = list(values[0])
    assert all(list(v) == keys for v in values)
    mean = {}
    missing = {}
    for col in keys[keys.index("negative") + 1 :]:
        x = [v[col] for v in values if v[col] is not None]
        mean[col] = float(np.mean(x)) if len(x) == len(values) else None
        if x and len(x) != len(values):
            missing[col] = dict(defined=len(x), value=float(np.mean(x)))
    return mean, missing


def intervals(dat):
    v = np.asarray(dat)
    z = v.mean(0)
    valid = np.isfinite(z[1:])
    vals = z[1:][valid]
    return dict(
        point=float(z[0]),
        low=float(np.quantile(vals, 0.025)) if len(vals) else None,
        high=float(np.quantile(vals, 0.975)) if len(vals) else None,
        usable=len(vals),
    )


@dataclass
class Score:
    rows: list
    boot: np.ndarray
    g: np.ndarray
    hit: np.ndarray
    fp: np.ndarray


def delta(x, y, paper):
    assert np.array_equal(x.g, y.g) and x.g.ndim == 1
    assert x.boot.shape[0] == 15
    assert len(y.rows) in (15, 1)
    z = x.boot - y.boot
    pos = x.g
    diff = x.hit - y.hit
    items = diff.mean(0)
    ok = pos > 0
    recall = items[ok] / pos[ok]
    info = intervals(z)
    close(items.sum() / pos.sum(), info["point"])
    info.update(
        sources=z[:, 0].reshape(5, 3).mean(1).tolist(),
        schedules=z[:, 0].reshape(5, 3).mean(0).tolist(),
        starts=z[:, 0].tolist(),
        wins=int((z[:, 0] > 0).sum()),
        losses=int((z[:, 0] < 0).sum()),
        by_photo=float(np.mean(recall)),
        median_photo=float(np.median(recall)),
        photos_better=int((items[ok] > 1.0e-10).sum()),
        photos_worse=int((items[ok] < -1.0e-10).sum()),
        positive_photos=int(ok.sum()),
    )
    for rate in [1, 5]:
        number = max(1, math.ceil(len(pos) * rate / 100))
        info["remove_" + str(rate) + "pct"] = ns.loss_sensitivity(items, pos, number)
    if paper == "nccd":
        info["one_frame"] = ns.loss_sensitivity(items, pos, 391)
    return info, z


def exemplar(doc, x, y):
    # R1 uses the original full-panel threshold separately for each particular model.
    for r in [x, y]:
        assert r.rows[0]["key"].startswith("0_0_")
    ids = doc["ids"]
    p = x.g
    record = []
    for i in np.flatnonzero(p > 0):
        d = x.hit[0, i] - y.hit[0, i]
        record.append(
            dict(
                id=ids[i],
                delta=float(d / p[i]),
                positive=int(p[i]),
                recall=float(x.hit[0, i] / p[i]),
                direct=float(y.hit[0, i] / p[i]),
                fp=float(x.fp[0, i]),
                fp_direct=float(y.fp[0, i]),
            )
        )
    result = {}
    for sign, k in [(1, "higher"), (-1, "lower")]:
        candidates = [r for r in record if sign * r["delta"] > 0]
        if candidates:
            m = float(np.median([a["delta"] for a in candidates]))
            r = min(candidates, key=lambda a: (abs(a["delta"] - m), a["id"]))
            result[k] = dict(selected=r, n=len(candidates), median=m)
    result.update(tie=sum(x["delta"] == 0 for x in record), positive=len(record))
    return result, record


def run(root, study, indices, dest, phase):
    dest.mkdir(parents=True, exist_ok=True)
    design = load(study / "scoring.json")
    digest = hashfile(study / "scoring.json")
    initial = load(study / "models.json")
    assert hashfile(study / "models.json") == design["models"] and design["lock"] == hashfile(
        study / "lock.json"
    )
    access = load(study / "access.json")
    assert access["lock"] == design["lock"]
    records = {}
    items = []
    summary = []
    contrasts = {}
    areas = {}
    ex = {}
    rank = defaultdict(dict)
    missing = {}
    seeds = []
    decomp = []
    for g in ALL:
        if not any(planned(g, s, phase) for s in TRAITS):
            continue
        manifest = indices / g / "manifest.json"
        assert hashfile(manifest) == design["test"][g]["manifest"]
        doc = load(manifest)
        assert sorted(set(doc["ids"])) == doc["ids"]
        counts = access["counts"][g]
        for scope in TRAITS:
            arms = planned(g, scope, phase)
            if not arms:
                continue
            catalog0 = catalog(scope, g, initial, design)
            for arm in arms:
                rows = []
                b = []
                hits = []
                fps = []
                keys = (
                    [f"{i}_{j}_{arm}" for i in range(5) for j in range(3)]
                    if arm != "original"
                    else ["original"]
                )
                for k in keys:
                    r, u, pos, h, fp = read_one(
                        root / scope / g, design, records, digest, scope, g, k, catalog0[k], counts
                    )
                    rows.append(r)
                    b.append(u)
                    hits.append(h)
                    fps.append(fp)
                items.extend(rows)
                m = Score(rows, np.stack(b), pos, np.stack(hits), np.stack(fps))
                avg, drops = describe(rows)
                ci = intervals(m.boot)
                close(ci["point"], avg["r1"])
                base = dict(dataset=g, scope=scope, arm=arm)
                summary.append(
                    dict(
                        **base,
                        fits=len(keys),
                        **avg,
                        low=ci["low"],
                        high=ci["high"],
                        usable=ci["usable"],
                    )
                )
                if drops:
                    missing["/".join((g, scope, arm))] = drops
                if len(rows) == 15:
                    for sid in range(5):
                        for seed in range(3):
                            dat = rows[3 * sid + seed]
                            seeds.append(
                                dict(
                                    **base,
                                    src=sid,
                                    schedule=seed,
                                    r1=dat["r1"],
                                    ap16=dat["ap16"],
                                    dice=dat["op_dice_micro"],
                                    precision=dat["p1"],
                                )
                            )
                    for axis in (0, 1):
                        for z0 in range((5, 3)[axis]):
                            sub = [x for i, x in enumerate(rows) if (i // 3, i % 3)[axis] == z0]
                            a, _ = describe(sub)
                            decomp.append(
                                dict(**base, axis=("source", "schedule")[axis], level=z0, **a)
                            )
                rank[g][scope, arm] = m
                print(
                    g,
                    scope,
                    arm,
                    len(keys),
                    round(avg["r1"] * 100, 4),
                    round(avg["ap16"] * 100, 4),
                    flush=True,
                )
        for scope, arm in rank[g]:
            ref = PAIRINGS[scope]
            if ref == (scope, arm):
                continue
            x, y = rank[g][ref], rank[g][scope, arm]
            key = "/".join((ref[0], ref[1], scope, arm))
            d, z = delta(x, y, g)
            contrasts[g + "/" + key] = d
            if g in MAIN:
                areas.setdefault(key, {})[g] = z
            if g in ("uk", "nccd") and (scope, arm) == ("common", "direct"):
                ex[g], full = exemplar(doc, x, y)
                savecsv(dest / (g + "_illustration_pool.csv"), full)
        if ("adapt", "union") in rank[g]:
            for arm in DEST:
                x, y = rank[g]["adapt", arm], rank[g]["common", arm]
                contrasts[g + "/adapt/" + arm + "/common/" + arm] = delta(x, y, g)[0]
        del rank[g]
    for k, pairs in areas.items():
        if len(pairs) == 2:
            v = sum(pairs.values()) / 2
            ci = intervals(v)
            mat = v[:, 0].reshape(5, 3)
            ci.update(
                sources=mat.mean(1).tolist(),
                schedules=mat.mean(0).tolist(),
                starts=mat.ravel().tolist(),
                omit_source=[float(np.delete(mat, j, axis=0).mean()) for j in range(5)],
            )
            contrasts["equal/" + k] = ci
    savecsv(dest / "runs.csv", items)
    savecsv(dest / "estimates.csv", summary)
    savecsv(dest / "by_start.csv", seeds)
    savecsv(dest / "by_source_or_seed.csv", decomp)
    save(dest / "paired.json", contrasts)
    save(dest / "examples.json", ex)
    save(dest / "undefined.json", missing)
    save(
        dest / "evidence.json",
        dict(
            files={
                p.name: hashfile(p) for p in sorted(dest.glob("*")) if p.name != "evidence.json"
            },
            identity=records,
            scoring=digest,
            phase=phase,
            records=len(items),
        ),
    )
    print(
        "checked",
        len(items),
        "models by dataset",
        len(summary),
        "means",
        len(contrasts),
        "paired contrasts",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("root", "study", "indices", "dest"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--phase", choices=("primary", "main", "full", "extended"), default="extended")
    a = ap.parse_args()
    run(a.root, a.study, a.indices, a.dest, a.phase)
