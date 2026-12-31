"""Reconstruct image, work-lot and collection summaries from numerical records.

All pixel scores are proportions. A positive contrast means better performance
of the shared method. No photographs, dense reference masks or GPU required.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from .design import DATASETS, NBOOT, PRIMARY, SEEDS
from .evaluation import prefix, tasks
from .files import read, verify
from .resampling import estimate_mae, indices, interval, lotmean, replay
from .scores import combine, summary
from .tabulate import stats


def write(out, rows):
    assert rows
    out.parent.mkdir(exist_ok=True, parents=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with out.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def label_name(task, method, panel):
    tag, seed, role, _ = task
    if tag.startswith("alt"):
        rule, n, d = "alternate", 128, 0
    else:
        rule, nb, draw = tag.split("-")
        n, d = int(nb), int(draw)
    return dict(
        panel=panel,
        rule=rule,
        n=n,
        draw=d,
        seed=-1 if role in ("sam", "automatic") else seed,
        role=role,
        method=method,
    )


def tables(a):
    return {n: a[n] for n in a.files}


def check_stats(stat, h, rows):
    s = summary(np.asarray(h, dtype=np.int64))
    for k, v in stat.items():
        if v is None:
            assert s[k] is None
        else:
            np.testing.assert_allclose(s[k], v, atol=1.0e-11, rtol=1.0e-12)
    assert s["pos"] == int(rows[:, 0].sum()) and s["neg"] == int(rows[:, 1].sum())
    assert s["tp"] == int(rows[:, 0, 2:].sum()) and s["fp"] == int(rows[:, 1, 2:].sum())


def report_errors(areas, lot, stored):
    keys = stored["audit_headers"].tolist()
    matrix = stored["audit"]
    for kind in ("miss", "gain"):
        truth = stored[kind].astype(np.float64)
        total = float(truth.sum())
        y = 1.0e4 * total / areas.sum()
        denom = np.bincount(lot, weights=areas)
        for method in ("estimate", "plugin", "direct", "reuse", "fold", "withdraw"):
            name = kind + "_" + method
            if name not in keys:
                continue
            error = matrix[:, keys.index(name)] - truth
            label = lotmean(lot, areas, error)
            row = dict(
                kind=kind,
                estimator=method,
                truth=y,
                total=total,
                area=int(areas.sum()),
                lots=len(denom),
                signed=1.0e4 * error.sum() / areas.sum(),
                lot_bias=label.mean(),
                mae=np.abs(label).mean(),
                rmse=np.sqrt((label**2).mean()),
                p90=np.quantile(np.abs(label), 0.90),
                max_error=np.abs(label).max(),
            )
            if method in ("estimate", "direct") and kind + "_diag" in keys:
                pre = kind + ("_direct_" if method == "direct" else "_")
                a, b = [matrix[:, keys.index(pre + k)] for k in ["diag", "interaction"]]
                di = np.bincount(lot, weights=a) * (1.0e4 / denom) ** 2
                inter = np.bincount(lot, weights=b) * (1.0e4 / denom) ** 2
                row.update(
                    diagonal=di.mean(),
                    interaction=inter.mean(),
                    mse_est=(di + inter).mean(),
                    signed_second_moment=int((di + inter < 0).sum()),
                    negative_miss_estimates=int(
                        (np.bincount(lot, weights=error + truth) < 0).sum()
                    )
                    if kind == "miss"
                    else None,
                )
            yield row


def geometry(folder, panel, filename="spatial.npz"):
    with np.load(folder / filename) as source:
        rows = []
        for key in source.files:
            name, s = key.rsplit("_", 1) if key != "prior" else ("prior", "-1")
            raw = source[key]
            rows.append(dict(panel=panel, method=name, seed=int(s), **combine(raw)))
    return rows


def teacher(folder, panel):
    with np.load(folder / "teachers.npz") as source:
        array = source["counts"]
    keys = ["cracktree260", "crack500", "crackls315", "cfd", "s2ds_crack", "intersection"]
    out = []
    for key, col in zip(keys, array.transpose(1, 0, 2), strict=True):
        accepted, miss, total = map(int, col.sum(0))
        out.append(
            dict(
                panel=panel,
                teacher=key,
                accepted=accepted,
                real_in_background=miss,
                all_crack=total,
                share_cracks=miss / total if total else None,
                contamination=miss / accepted if accepted else None,
                photos=len(col),
                affected=int((col[:, 1] > 0).sum()),
            )
        )
    return out


def accepted(v):
    x = v.sum(0).astype(np.int64)
    p, n = x.sum(1)
    tp, fp = x[:, 2:].sum(1)
    return dict(
        screen_pos=int(p),
        screen_neg=int(n),
        screen_tp=int(tp),
        screen_fp=int(fp),
        screen_recall=tp / p if p else None,
        screen_fpr=fp / n if n else None,
    )


def collect(root, panel, extra=False, spatial=True, deep=True):
    """Tabulate one panel. Optional verification uses complete sufficient counts."""
    folder = root / ("resolution" if extra else "survey") / panel
    out = folder / "reports"
    metrics = []
    audits = []
    samples = []
    with np.load(folder / "ids.npz") as source:
        ids = tables(source)
    detail = {}
    for task in tasks(panel, extra):
        tag, s, role, names = task
        if tag not in detail:
            with np.load(folder / (tag + ".npz")) as source:
                detail[tag] = tables(source)
            item = detail[tag]
            count = item["checks"]
            hit = item["hits"]
            np.testing.assert_array_equal(item["positive"] + hit, ids["positive"])
            np.testing.assert_array_equal(
                item["positive"] + item["negative"] + count, ids["eligible"]
            )
            samples.append(
                dict(
                    panel=panel,
                    tag=tag,
                    images=len(count),
                    area=int(ids["eligible"].sum()),
                    total=int(count.sum()),
                    hits=int(hit.sum()),
                    coverage=float(count.sum() / ids["eligible"].sum()),
                    sampled_positive=float(hit.sum() / ids["positive"].sum())
                    if ids["positive"].sum()
                    else None,
                    yield_fraction=float(hit.sum() / count.sum()) if count.sum() else None,
                    mean=count.mean(),
                    p05=np.quantile(count, 0.05),
                    p95=np.quantile(count, 0.95),
                    zero=int((count == 0).sum()),
                    zero_hit=int((hit == 0).sum()),
                )
            )
        info = detail[tag]
        path = folder / "measures" / prefix(task)
        record = read(path / "summary.json")
        assert set(record) == set(names)
        for method, section in record.items():
            key = label_name(task, method, panel)
            f = path / (method + ".npz")
            verify(f, section["sha"])
            with np.load(f, allow_pickle=False) as source:
                movement = source["movement"].astype(np.int64)
                np.testing.assert_array_equal(
                    movement.sum(2), np.stack((info["positive"], info["negative"]), 1)
                )
                assert stats(movement) == section["changes"]
                if deep:
                    check_stats(section["all"], source["hist"], movement)
                    if "test" in section:
                        check_stats(
                            section["test"],
                            source["test_hist"],
                            movement[ids["part"] == "test"],
                        )
                    if "far" in section:
                        far = summary(source["far_hist"].astype(np.int64))
                        for key2, value in far.items():
                            if value is None:
                                assert section["far"][key2] is None
                            else:
                                np.testing.assert_allclose(
                                    value, section["far"][key2], rtol=1.0e-11, atol=1.0e-13
                                )
                    for group in ("lot", "ordered"):
                        if group + "_r1" not in source.files:
                            continue
                        blob = {
                            k[len(group) + 1 :]: source[k]
                            for k in source.files
                            if k.startswith(group + "_")
                        }
                        boot = replay(blob, indices(panel, len(blob["blocks"])))
                        np.testing.assert_allclose(boot, blob["r1"], rtol=0, atol=1.0e-13)
                report = dict(**key, **section["all"], **section["changes"])
                for mode in ["test", "far"]:
                    if mode in section:
                        report.update({mode + "_" + k: v for k, v in section[mode].items()})
                if "accepted" in source.files:
                    report.update(accepted(source["accepted"]))
                blank = ids["positive"] == 0
                flags = movement[blank, 1, 2:].sum(1)
                report.update(
                    reference_blank=int(blank.sum()),
                    reference_blank_fp=int(flags.sum()),
                    reference_blank_area=int(movement[blank].sum()),
                    reference_blank_flagged=int((flags > 0).sum()),
                )
                metrics.append(report)
                if "miss" in source.files:
                    item = {k: source[k] for k in ["miss", "gain", "audit", "audit_headers"]}
                    np.testing.assert_array_equal(item["miss"], movement[:, 0, :2].sum(1))
                    np.testing.assert_array_equal(
                        item["gain"], movement[:, 0, 2] - movement[:, 0, 1]
                    )
                    for v in report_errors(ids["eligible"], ids["lot"], item):
                        audits.append(dict(**key, **v))
    write(out / "maps.csv", metrics)
    write(out / "estimates.csv", audits)
    write(out / "samples.csv", samples)
    if spatial:
        write(out / "geometry.csv", geometry(folder, panel))
        write(out / "geometry_far.csv", geometry(folder, panel, "spatial_far.npz"))
    if panel in PRIMARY and not extra:
        write(out / "teacher.csv", teacher(folder, panel))
    print(panel, "rows", len(metrics), len(audits), len(samples), flush=True)


def curve(path, group, ids, panel, measure):
    with np.load(path) as item:
        if measure == "r1":
            return item[group + "_r1"]
        assert measure == "mae"
        delta = (
            item["audit"][:, item["audit_headers"].tolist().index("miss_estimate")]
            - item["miss"]
        )
        per = lotmean(ids[group], ids["eligible"], delta)
        return estimate_mae(per, indices(panel, len(per)))


def summary_row(key, x):
    assert x.shape == (NBOOT + 1,)
    value, lo, hi = interval(x)
    return dict(**key, mean=value, lo=lo, hi=hi)


def contrasts(root, out):
    """Reconstruct both paired effects and all sensitivity scopes."""
    report = []
    curves = {}
    for n, draws in [(128, 5), (32, 3), (8, 3)]:
        for method, measure in [
            ("profile_unet", "r1"),
            ("distance_unet", "r1"),
            ("half", "mae"),
        ]:
            for group in (
                ["lot", "ordered"] if n == 128 and method != "distance_unet" else ["lot"]
            ):
                shape = (len(PRIMARY), len(SEEDS), draws, NBOOT + 1)
                ref = np.empty(shape)
                new = np.empty(shape)
                for j, panel in enumerate(PRIMARY):
                    folder = root / "survey" / panel
                    with np.load(folder / "ids.npz") as inputs:
                        ids = tables(inputs)
                    for seed in SEEDS:
                        for d in range(draws):
                            name = "eight" if n == 8 else "main"
                            p = folder / "measures" / f"both-{n}-{d}-s{seed}-{name}"
                            for A, m in [(ref, method), (new, "shared")]:
                                A[j, seed, d] = curve(
                                    p / (m + ".npz"), group, ids, panel, measure
                                )
                # Values in recall percentage points or missed pixels per 10,000.
                scale = 100.0 if measure == "r1" else 1.0
                ref *= scale
                new *= scale
                sign = 1.0 if measure == "r1" else -1.0
                meta = dict(n=n, method=method, measure=measure, group=group)

                def show(label, v, w):
                    pooled = v.reshape(-1, NBOOT + 1).mean(0)
                    base = w.reshape(-1, NBOOT + 1).mean(0)
                    effect = sign * (pooled - base)
                    prefix = f"{n}_{method}_{measure}_{group}_{label}"
                    curves[prefix] = effect
                    row = summary_row(dict(**meta, scope=label), effect)
                    row.update(shared=pooled[0], control=base[0])
                    if measure == "mae":
                        pct = 100.0 * effect / base
                        p, a, b = interval(pct)
                        row.update(percent=p, pct_lo=a, pct_hi=b)
                    report.append(row)

                show("all", new, ref)
                for i, panel in enumerate(PRIMARY):
                    show(panel, new[i], ref[i])
                    keep = np.arange(len(PRIMARY)) != i
                    show("omit-" + panel, new[keep], ref[keep])
                for s in SEEDS:
                    show("state-" + str(s), new[:, s], ref[:, s])
                for d in range(draws):
                    show("draw-" + str(d), new[:, :, d], ref[:, :, d])
    write(out / "contrasts.csv", report)
    np.savez_compressed(out / "paired_effects.npz", **curves)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("statistics", type=Path)
    p.add_argument("--panels", nargs="+", default=DATASETS)
    p.add_argument("--extra", action="store_true")
    p.add_argument("--no-spatial", action="store_true")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--contrasts", action="store_true")
    a = p.parse_args()
    if a.contrasts:
        contrasts(a.statistics, a.statistics / "reports")
    else:
        for k in a.panels:
            collect(a.statistics, k, a.extra, not a.no_spatial, not a.quick)
