"""Within-photo ranking diagnostics for the first 128 draw, using uninspected pixels.

Compare at each photo's 1% FPR, at exactly the number of pixels marked by
the original zero-cut map and at one percent of the uninspected area.
Ties are fractional. These are ranking summaries, not thresholds for a work site.
"""

import argparse
from pathlib import Path

import numpy as np

from . import checks, observations
from . import evaluation as ev
from .design import PRIMARY, SEEDS
from .files import read, seq
from .scores import crossing, histogram
from .summarize import write

COLUMNS = (
    "positive",
    "negative",
    "area_marked",
    "hits_initial",
    "hits_new",
    "fp_new",
    "hits_r1",
    "hits_equal",
    "hits_top",
    "hits_ceiling",
    "inversions",
)
ARMS = ("shared", "profile_unet", "distance_unet", "half")


def targets(tp, total, n):
    assert tp.shape == total.shape
    assert 0 <= n <= total[-1]
    if n == 0:
        return 0.0
    if n == total[-1]:
        return float(tp[-1])
    j = np.searchsorted(total, n, side="right")
    before = int(total[j - 1]) if j else 0
    hits = int(tp[j - 1]) if j else 0
    return hits + (tp[j] - hits) * ((n - before) / (total[j] - before))


def assess(t, z, base):
    h = histogram(t, z)
    p, q = h.cumsum(1, dtype=np.int64)
    total = p + q
    m = base >= 0
    w = t[:, m].sum(1, dtype=np.int64)
    ask = int(w.sum())
    hits = float(targets(p, total, ask))
    cap = min(ask, int(p[-1]))
    assert hits <= cap + 1.0e-7
    r = crossing(p, q, 0.01) if q[-1] else np.nan
    # Strict reversal of the initial marked/unmarked ordering on at least one valid pair.
    seen = t.sum(0) > 0
    unflag = seen & ~m
    flag = seen & m
    switched = bool(flag.any() and unflag.any() and z[flag].min() < z[unflag].max())
    return np.array(
        [
            p[-1],
            q[-1],
            ask,
            w[0],
            p[32767],
            q[32767],
            r,
            hits,
            targets(p, total, total[-1] / 100.0),
            cap,
            int(switched),
        ],
        np.float64,
    )


def collect(paths, panel):
    paths.seal()
    rows = paths.eligible(panel)
    root = paths.source / panel
    tag = ev.FIRST
    prior = ev.raw_maps(root, "prior")
    sites, y = checks.get(root, tag, rows)
    full = observations.read_truth(paths, panel)
    t = observations.counts(rows, full, sites, y)
    out = paths.outputs / panel
    data = {"prior": []}
    jobs = {}
    for s in SEEDS:
        log, where = ev.jobpath(paths, panel, (tag, s, "main", ()))
        jobs[s] = (log, where, read(log / "complete.json")["blocks"])
        for arm in ARMS:
            data[arm + "_" + str(s)] = []
    for v in seq(len(rows), ev.CHUNK):
        slug = "%05d" % v.start
        u = ev.automatic(prior[v])[0]
        a = t[v]
        data["prior"].extend(assess(g, b, b) for g, b in zip(a, u))
        for s, (log, where, blocks) in jobs.items():
            pack, _ = ev.map_block(log, where, slug, blocks[slug])
            for arm in ARMS:
                z = pack.fetch(arm)
                data[arm + "_" + str(s)].extend(assess(g, c, b) for g, c, b in zip(a, z, u))
    vals = {key: np.stack(series) for key, series in data.items()}
    np.testing.assert_array_equal(vals["prior"][:, 3], vals["prior"][:, 7])
    np.savez_compressed(out / "within.npz", **vals)
    print("Within", panel, len(rows), flush=True)


def report(folder, panel):
    with np.load(folder / "within.npz") as pack:
        items = {k: pack[k] for k in pack.files}
    out = []
    for name, x in items.items():
        arm, s = name.rsplit("_", 1) if name != "prior" else ("prior", "-1")
        seed = int(s)
        keep = x[:, 0] > 0
        np.testing.assert_array_equal(x[:, :4], items["prior"][:, :4])
        total = x.sum(0)
        from_base = x[:, 7] - x[:, 3]
        ref = items["profile_unet_" + str(max(0, seed))]
        from_profile = x[:, 7] - ref[:, 7]
        assert (x[:, 1] > 0).all()
        data = dict(
            panel=panel,
            method=arm,
            seed=seed,
            n=len(x),
            eligible_images=int(keep.sum()),
            pos=int(total[0]),
            neg=int(total[1]),
            marked=int(total[2]),
            initial_hits=int(total[3]),
            fixed_hits=int(total[4]),
            fixed_fp=int(total[5]),
            pooled_within_r1=total[6] / total[0],
            mean_within_r1=(x[keep, 6] / x[keep, 0]).mean(),
            same_area_hits=total[7],
            equal_recall=total[7] / total[0],
            equal_precision=total[7] / total[2] if total[2] else None,
            top_one=total[8] / total[0],
            oracle=int(total[9]),
            orders_changed=int(total[10]),
            more=int(np.sum(from_base > 1e-6)),
            fewer=int(np.sum(from_base < -1e-6)),
            more_profile=int(np.sum(from_profile > 1e-6)) if seed >= 0 else None,
            fewer_profile=int(np.sum(from_profile < -1e-6)) if seed >= 0 else None,
        )
        out.append(data)
    write(folder / "reports" / "within.csv", out)


def test():
    rng = np.random.default_rng(3812)
    for i in range(72):
        n = 31
        code = rng.integers(-2, 3, n, dtype=np.int16)
        base = rng.integers(-2, 3, n, dtype=np.int16)
        if i < 2:
            base.fill(-1 if i == 0 else 1)
        ref = rng.integers(0, 4, (2, n))
        v = assess(ref, code, base)
        selected = code[:, None] == np.arange(-2, 3)[None, ::-1]
        totals = ref @ selected
        np.testing.assert_allclose(crossing(totals[0].cumsum(), totals[1].cumsum(), 0.01), v[6])
        for idx, N in ((7, int(v[2])), (8, float(ref.sum()) / 100.0)):
            hits = 0.0
            for a, b in totals.T:
                if a + b > 0:
                    mass = min(float(a + b), N)
                    hits += mass * a / (a + b)
                    N -= mass
            np.testing.assert_allclose(hits, v[idx])
        assert assess(ref, base, base)[7] == v[3]
    print("72 tied within-photograph cases passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, nargs="?")
    p.add_argument("--maps", type=Path)
    p.add_argument("--panels", nargs="+", default=PRIMARY)
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    if a.run is None:
        test()
    else:
        for panel in a.panels:
            if a.report:
                report(a.run / "survey" / panel, panel)
            else:
                collect(observations.Paths(a.run, a.maps), panel)
