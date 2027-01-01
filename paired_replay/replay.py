"""Numerical replay for the retrospective checks. Requires only Python and NumPy."""

import argparse
import csv
import hashlib
import json
import os
from bisect import bisect_left
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
from numpy.testing import assert_array_equal as eq

HERE = Path(__file__).resolve().parent
SURVEYS = {
    "first": ["afri", "dense", "fresh", "pave"],
    "fixed": ["afri", "dense", "fresh", "pave"],
    "later": ["dam", "cali", "metu"],
}


def checksum(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check():
    if not (HERE / "SHA256.json").is_file() or not (HERE / "counts").is_dir():
        raise FileNotFoundError(
            "Extract PairedReplay.zip in a fresh directory and run verify.py from there. See README.md."
        )
    manifest = json.loads((HERE / "SHA256.json").read_bytes())
    for path, h in manifest.items():
        p = (HERE / path).resolve()
        if HERE not in p.parents or checksum(p) != h:
            raise ValueError("Input differs: " + path)
    print("Verified", len(manifest), "files.")


def weights(key, n, fast):
    # One paired vector of lot multiplicities per survey, including all fitted states.
    if fast:
        return np.ones((1, n))
    seed = int.from_bytes(
        hashlib.sha256(("lots-v1|" + key + "|bootstrap").encode()).digest()[:16], "big"
    )
    w = np.random.Generator(np.random.PCG64(seed)).multinomial(n, [1 / n] * n, 5000)
    return np.vstack([np.ones(n), w])


def resample(v, w):
    # Recompute each 1% crossing. Each stored window has both bracketing scores.
    h = v["hist"]
    a = int(v["offset"])
    b = v["blocks"].astype("i8")
    before = v["left"].T.astype("i8")
    all_counts = v["totals"].T.astype("i8")
    eq(before.sum(0), h[:, :a].sum(1))
    eq(b.sum(0), h[:, a : a + b.shape[-1]])
    eq(all_counts.sum(0), h.sum(1))
    native = np.concatenate((before[:, :, None], b), 2).cumsum(2, dtype="i8")
    t, f = [np.ascontiguousarray(g, dtype="f8") for g in native.transpose(1, 0, 2)]
    result = []
    for j in range(0, len(w), 200):
        q = w[j : j + 200]
        p, n = (q @ all_counts).T
        limit = n / 100.0
        y = q @ f
        lower = (y <= limit[:, None]).sum(1) - 1
        if (lower < 0).any() or (lower + 1 >= y.shape[1]).any():
            raise ValueError("Need wider crossing window.")
        i = np.arange(len(lower))
        ratio = (limit - y[i, lower]) / (y[i, lower + 1] - y[i, lower])
        hit = (q * (t[:, lower] * (1.0 - ratio) + t[:, lower + 1] * ratio).T).sum(1)
        result.append(100 * hit / p)
    return np.concatenate(result)


def rate(v, w):
    h = v["hist"].astype("i8")
    tp, fp = h.cumsum(1)
    p, _n = h.sum(1)
    cur = chain(h)
    b = resample(v, w)
    assert abs(float(empirical(cur, 1.0)) - b[0]) < 1.0e-9
    ap = 100 * np.dot(h[0], tp / np.maximum(1.0, tp + fp)) / p
    sums = w @ v["totals"].T
    return {
        "R1": b,
        "P1": 100 * b * sums[:, 0] / (b * sums[:, 0] + sums[:, 1]),
        "R05": float(empirical(cur, 0.5)),
        "R2": float(empirical(cur, 2.0)),
        "AP": ap,
    }


def operational(a, m, s, w):
    lot = a["lot"]

    def agg(y):
        return w @ np.bincount(lot, weights=y)

    def rates(t, f, p, n):
        return {
            "recall": 100 * t / p,
            "FPR": 100 * f / n,
            "precision": 100 * t / (t + f),
            "Dice": 200 * t / (t + p + f),
        }

    p, n = agg(a["positive"]), agg(a["negative"])
    perf = a["op_" + m][s]
    d = agg(np.ones_like(lot))
    t, f, h, _r = map(agg, perf.T)
    out = rates(t, f, p, n)
    out["false_components"] = h / d
    size = a["sizes_" + m][s]
    eq(perf[:, 0], size[:, :, 2].sum(1))
    eq(perf[:, 1], size[:, :, 3].sum(1))
    eq(perf[:, 2], size[:, :, 1].sum(1))
    for ix, num in enumerate([1, 2, 3, 4, 16, 64]):
        out["false_ge" + str(num)] = agg(size[:, ix:, 1].sum(1)) / d
        out["loss_recall_below" + str(num)] = 100 * agg(size[:, :ix, 2].sum(1)) / p
    if m in ("all", "return"):
        tp = a["within_" + m + "_" + str(s)]
        pos = a["positive"]
        ok = (pos > 0) & (a["negative"] > 0)
        out["within_pooled"] = 100 * agg(tp) / p
        out["within_mean"] = 100 * agg(tp * ok / np.maximum(1, pos)) / agg(ok)
        if "provider_test" in a and a["provider_test"].any():
            sel = a["provider_test"]
            out["subset_n"] = int(sel.sum())
            out["subset_positive_n"] = int((sel & ok).sum())
            out["subset_recall_at_zero"] = 100.0 * perf[sel, 0].sum() / pos[sel].sum()
            out["subset_fpr_at_zero"] = 100.0 * perf[sel, 1].sum() / a["negative"][sel].sum()
            out["subset_within_pooled"] = 100.0 * tp[sel].sum() / pos[sel].sum()
            out["subset_within_equal"] = 100.0 * np.mean(tp[sel & ok] / pos[sel & ok])
    if "geo_" + m in a:
        vals = list(map(agg, a["geo_" + m][s].T))
        for i, k in [(0, "clDice"), (4, "BF1")]:
            x, b, y, c = vals[i : i + 4]
            out[k] = 200 * x * y / (x * c + y * b)
    return out


def paired(a, m):
    lot = a["lot"]
    n = int(lot.max()) + 1
    x = a["op_" + m][:, :, :2].astype("i8") - a["op_all"][:, :, :2].astype("i8")
    d = np.zeros((n, 3, 2), "i8")
    np.add.at(d, lot, x.transpose(1, 0, 2))

    def both(t):
        return (t[..., 0] > 0) & (t[..., 1] < 0)

    return [
        int(both(d.sum(1)).sum()),
        n,
        int(both(d).all(1).sum()),
        int(both(x.sum(0)).sum()),
        len(lot),
    ]


def combine(items):
    return {
        k: np.mean([d[k] for d in items], axis=0) for k in items[0] if all(k in d for d in items)
    }


def estimate(v):
    if np.ndim(v) == 0:
        return [float(v)]
    if len(v) == 1:
        return [float(v[0])]
    return [float(v[0]), *map(float, np.percentile(v[1:], [2.5, 97.5]))]


def compare(g):
    scores = {m: {k: estimate(x) for k, x in v.items()} for m, v in g.items()}
    for m, n in [
        ("return", "all"),
        ("return", "eight"),
        ("return", "omit"),
        ("return", "drop"),
        ("return", "single"),
        ("area", "all"),
    ]:
        if n not in g:
            continue
        scores[m + "-" + n] = {
            k: estimate(g[m][k] - g[n][k])
            for k in g[m]
            if k in g[n] and k not in ("subset_n", "subset_positive_n")
        }
    return scores


def chain(hist):
    t, f = hist.astype("i8").cumsum(1)
    x = np.r_[0, f]
    y = np.r_[0, t]
    k = np.r_[0, 1 + np.flatnonzero(x[1:] != x[:-1])]
    ix = np.r_[k[1:] - 1, len(x) - 1]
    return x[k], y[k], y[ix]


def upper_arrays(x, hi):
    # Take the upper monotone convex hull. Products use Python integers.
    a = []
    b = []
    for u, v in zip(x.tolist(), hi.tolist()):
        while len(a) >= 2 and (b[-1] - b[-2]) * (u - a[-1]) <= (v - b[-1]) * (a[-1] - a[-2]):
            a.pop()
            b.pop()
        a.append(u)
        b.append(v)
    a, b = np.array(a), np.array(b)
    assert np.all(np.interp(x, a, b) + 1.0e-5 >= hi)
    if len(a) > 1:
        assert np.all(np.diff(a) > 0) and np.all(np.diff(b) >= 0)
        assert np.all(np.diff(np.diff(b) / np.diff(a)) < 1.0e-12)
    return a, b


def hull(hist):
    x, _lo, hi = chain(hist)
    return upper_arrays(x, hi)


def inverse(H, y):
    x, t = H
    k = bisect_left(t, y)
    if k == 0:
        return 0.0
    return x[k - 1] + (y - t[k - 1]) / (t[k] - t[k - 1]) * (x[k] - x[k - 1])


def empirical(cur, rate, low=False):
    x, lo, hi = cur
    u = np.asarray(rate) * x[-1] / 100.0
    j = np.searchsorted(x, u, side="left")
    j = np.minimum(j, len(x) - 1)
    # Interpolate from the top of a vertical segment to the bottom of the next one.
    i = np.maximum(0, j - 1)
    z = hi[i] + (lo[j] - hi[i]) * (u - x[i]) / np.maximum(1, x[j] - x[i])
    y = np.where(np.abs(u - x[j]) < 1.0e-6, (lo if low else hi)[j], z)
    return y * 100.0 / hi[-1]


def envelope(H, rate):
    x, y = H
    return np.interp(np.asarray(rate) * x[-1] / 100.0, x, y) * 100.0 / y[-1]


def gaps(h, c):
    # Min, max, and the left and right values at every break in this range
    x, _lo, hi = c
    u, v = h
    assert x[-1] == u[-1] and hi[-1] == v[-1]
    xx = np.union1d(x, u)
    # Convert integer count locations only after set operations.
    xx = xx[(xx * 200 >= x[-1]) & (xx * 50 <= x[-1])]
    r = np.unique(np.r_[0.5, xx * 100.0 / x[-1], 2.0])
    a = empirical(c, r) - envelope(h, r)
    b = empirical(c, r, True) - envelope(h, r)
    b[0] = a[0]
    assert np.all(a + 1.0e-5 >= b)
    return r, a, b


def mix(z):
    # Aggregate exact functions using the union of their breakpoints.
    rr = np.unique(np.concatenate([s[0] for s in z]))
    va = []
    vb = []
    for x, hi, lo in z:
        j = np.searchsorted(x, rr)
        i = np.maximum(0, j - 1)
        v = hi[i] + (lo[j] - hi[i]) * (rr - x[i]) / np.maximum(1.0e-18, x[j] - x[i])
        va.append(np.where(x[j] == rr, hi[j], v))
        vb.append(np.where(x[j] == rr, lo[j], v))
    return rr, np.mean(va, 0), np.mean(vb, 0)


def minimum(r, hi, lo):
    w = int(np.argmin(lo))
    return float(lo[w]), float(r[w]), "left_limit" if lo[w] < hi[w] - 1.0e-7 else "attained"


def panel(tag, key, fast):
    with np.load(HERE / "counts" / tag / (key + ".npz"), allow_pickle=False) as d:
        a = {n: d[n] for n in d.files}
    lot = a["lot"]
    w = weights(key, int(lot.max()) + 1, fast)
    methods = ["all", "return", "area", "eight", "omit", "drop"]
    if tag != "first":
        methods.append("single")
    rows = {n: [] for n in methods}
    cur = []
    fits = []
    for s in range(3):
        hist = {}
        for m in methods:
            score = {}
            if m != "area":
                v = {j: a[f"{m}_{s}_{j}"] for j in ["hist", "totals", "left", "offset", "blocks"]}
                hist[m] = v["hist"].astype("i8")
                eq(
                    v["totals"],
                    np.array([np.bincount(lot, weights=a[i]) for i in ("positive", "negative")]),
                )
                score.update(rate(v, w))
            if m in ("all", "return", "area"):
                score.update(operational(a, m, s, w))
                if m != "area":
                    eq(hist[m][:, :32768].sum(1), a["op_" + m][s, :, :2].sum(0))
            rows[m].append(score)
        h = hull(hist["all"])
        c = chain(hist["return"])
        d = gaps(h, c)
        cur.append(d)
        lo, x, kind = minimum(*d)
        fits.append(
            {
                "design": tag,
                "survey": key,
                "fit": s,
                "SAM_R1": float(rows["all"][s]["R1"][0]),
                "update_R1": float(rows["return"][s]["R1"][0]),
                "SAM_upper_R1": float(envelope(h, 1.0)),
                "min_gap": lo,
                "at_FPR": x,
                "type": kind,
            }
        )
    return (
        {m: combine(r) for m, r in rows.items()},
        {m: paired(a, m) for m in ["area", "return"]},
        cur,
        fits,
    )


def stress(curves):
    low, where, kind = minimum(*mix(curves))
    return {
        "min_gap": low,
        "false_positive_rate": where,
        "at": kind,
        "strictly_positive": sum(minimum(*x)[0] > 0 for x in curves),
        "comparisons": len(curves),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick", action="store_true", help="Skip lot resampling. Point estimates are unchanged."
    )
    parser.add_argument("--out", type=Path, default=Path("recalculated"))
    args = parser.parse_args()
    check()
    dest = args.out.resolve()
    dest.mkdir(exist_ok=True, parents=True)
    result = {}
    sheets = []
    for tag, panels in SURVEYS.items():
        arms = []
        signs = []
        ss = []
        repo = {}
        for k in panels:
            a, b, c, rows = panel(tag, k, args.quick)
            repo[k] = {"metrics": compare(a), "strict_both": b, "envelope": stress(c)}
            arms.append(a)
            signs.append(b)
            ss.extend(c)
            sheets.extend(rows)
        summary = compare({m: combine([d[m] for d in arms]) for m in arms[0]})
        counts = {m: np.sum([b[m] for b in signs], axis=0).tolist() for m in signs[0]}
        tests = stress(ss)
        repo["mean"] = {"metrics": summary, "strict_both": counts, "envelope": tests}
        if tag == "first":
            repo["sensitivity"] = {
                "omitted_survey": {
                    k: estimate(
                        np.mean(
                            [
                                x["return"]["R1"] - x["all"]["R1"]
                                for key, x in zip(panels, arms)
                                if key != k
                            ],
                            0,
                        )
                    )
                    for k in panels
                }
            }
        result[tag] = repo
        print(
            tag,
            "SAM and corrected R1 {:.5f} {:.5f}".format(
                summary["all"]["R1"][0], summary["return"]["R1"][0]
            ),
            "difference",
            np.round(summary["return-all"]["R1"], 5),
            "minimum vs upper hull {:.5f}".format(tests["min_gap"]),
            "lots with both counts lower {}/{}".format(*counts["area"][:2]),
            flush=True,
        )
    stem = "_quick" if args.quick else ""
    (dest / ("results" + stem + ".json")).write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf8"
    )
    with (dest / ("thresholds" + stem + ".csv")).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=sheets[0])
        w.writeheader()
        w.writerows(sheets)
    with (dest / ("means" + stem + ".csv")).open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["design", "method_or_difference", "metric", "estimate", "low_95", "high_95"])
        for tag, p in result.items():
            for m, stat in p["mean"]["metrics"].items():
                for metric, value in stat.items():
                    w.writerow([tag, m, metric] + value + [""] * (3 - len(value)))


if __name__ == "__main__":
    main()
