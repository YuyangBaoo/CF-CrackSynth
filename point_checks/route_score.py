"""Reconstruct hidden native counts after the route estimates are sealed.

The mask service supplies bit streams only in this phase. Verification includes
exact agreement with the sparse records and a direct full-grid tally check.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import checks, inventory, priors, route_checks, route_predict, scores
from .audit import quantize
from .design import SEEDS
from .files import read, save, verify
from .proposal import areas, cell_ids
from .resampling import certificate, indices, lotmean
from .route_inputs import ORDER
from .route_maps import NAMES

ARMS = ("prior",) + NAMES


def counts(truth, panel, r, ids, loc, t, control):
    h, w = r["h"], r["w"]
    raw = route_checks.raw(truth, panel, r, ids)
    y = np.unpackbits(raw, count=h * w).reshape(h, w)
    np.testing.assert_array_equal(y.ravel()[loc.pixel], t)
    y.ravel()[loc.pixel] = 0
    indices = np.flatnonzero(y)
    positive = np.bincount(cell_ids((h, w), indices), minlength=65536).reshape(256, 256)
    total = areas((h, w))
    np.subtract.at(total.ravel(), loc.cell, 1)
    assert (
        (total >= positive).all()
        and positive.sum() == len(indices)
        and total.sum() == h * w - 128
    )
    if control:
        y.ravel()[loc.pixel] = t
        full = scores.counts(y, loc)
        np.testing.assert_array_equal(full[0], positive)
        np.testing.assert_array_equal(full.sum(0), total)
    return np.stack((positive, total - positive))


def run(a, panel):
    root = a.frames / panel
    rows, rgb = inventory.load(root)
    n = len(rows)
    assert n == len(rgb)
    query = a.queries / panel
    sites, ans = checks.get(query, route_checks.NAME, rows)
    ledger = read(a.ledger / "seal.json")
    info = route_predict.headers(a.frames, a.queries, panel)
    verify(a.truth / panel / "sealed.json", read(root / "index.json")["reference"])
    ids = read(a.truth / panel / "sealed.json")
    prior = priors.get(root)
    group = np.array([r["lot"] for r in rows])
    lots = group.max() + 1
    boot = indices(panel, lots)
    records = {s: {k: np.zeros((lots, 2, 65536), dtype=np.int64) for k in ARMS} for s in SEEDS}
    eligible = np.array([r["h"] * r["w"] - 128 for r in rows], dtype=np.int64)
    diff = np.zeros((len(SEEDS), len(ARMS), n), dtype=np.float64)
    missed = np.zeros_like(diff, dtype=np.int64)
    within = np.zeros_like(diff, dtype=np.float64)
    positive = np.zeros(n, dtype=np.int64)
    fixed = [k for k in NAMES if k != "all"]
    dest = a.out / panel
    dest.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(a.workers) as worker:
        for tag, sl in route_predict.blocks(rows):
            key = panel + "/" + tag
            f = a.ledger / (key + ".json")
            verify(f, ledger[key])
            heading = dict(info, start=sl.start, stop=sl.stop)
            report, store = route_predict.checked(f, a.maps / key, heading)

            def measured(i, start=sl.start):
                return counts(a.truth, panel, rows[i], ids, sites[i], ans[i], i == start)

            y = list(worker.map(measured, range(sl.start, sl.stop)))
            base = quantize(np.asarray(prior[sl], dtype="float32").mean(1))
            for j, b in enumerate(y):
                positive[sl.start + j] = b[0].sum()
            for s in SEEDS:
                audits = report["audit"][str(s)]
                for im, k in enumerate(ARMS):
                    z = base if k == "prior" else store.fetch(k + "_" + str(s))
                    hist = records[s][k]
                    for j, (target, code, estimate) in enumerate(
                        zip(y, z, audits, strict=True)
                    ):
                        i = j + sl.start
                        counts_by_bin = scores.histogram(target, code)
                        hist[group[i]] += counts_by_bin
                        cm = counts_by_bin.cumsum(axis=1)
                        within[s, im, i] = scores.crossing(cm[0], cm[1], 0.01)
                        m = int(target[0][code < 0].sum())
                        missed[s, im, i] = m
                        if k in fixed:
                            diff[s, im, i] = estimate[k]["miss_estimate"] - m
            print(panel, sl.stop, n, flush=True)
    np.savez_compressed(dest / "support.npz", lot=group, eligible=eligible, positive=positive)
    base_hist = None
    table = []
    for s in SEEDS:
        for im, k in enumerate(ARMS):
            h = records[s][k]
            pooled = h.sum(0)
            if k == "prior":
                if base_hist is None:
                    base_hist = h
                else:
                    np.testing.assert_array_equal(base_hist, h)
            metrics = scores.summary(pooled)
            assert pooled.sum() == eligible.sum() and metrics["pos"] == positive.sum()
            assert metrics["miss"] == missed[s, im].sum()
            rate, cert = certificate(h, boot)
            np.testing.assert_allclose(rate[0], metrics["r1"], atol=1e-13, rtol=0)
            values = dict(**cert, hist=pooled, actual=missed[s, im], within=within[s, im])
            metrics["within"] = within[s, im].sum() / positive.sum()
            if k in fixed:
                residual = diff[s, im]
                errors = lotmean(group, eligible, residual)
                metrics["mae"] = np.abs(errors).mean()
                metrics["bias"] = errors.mean()
                values.update(residual=residual, lot_error=errors)
            np.savez_compressed(dest / (k + "_" + str(s) + ".npz"), **values)
            table.append(dict(panel=panel, method=k, seed=s, n=n, lots=int(lots), **metrics))
    save(dest / "summary.json", table)
    print(panel, "verified", len(table), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("frames", "queries", "ledger", "maps", "truth", "out", "receipt"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--panels", nargs="+", choices=ORDER, default=ORDER)
    parser.add_argument("--workers", type=int, default=6)
    a = parser.parse_args()
    # The public receipt must identify every sealed file before references are opened.
    m = read(a.ledger / "seal.json")
    reg = read(a.receipt)
    assert set(reg) == set(ORDER)
    assert {k: h for r in reg.values() for k, h in r["maps_and_estimates"].items()} == m
    for key, h in m.items():
        verify(a.ledger / (key + ".json"), h)
    for panel in a.panels:
        run(a, panel)
