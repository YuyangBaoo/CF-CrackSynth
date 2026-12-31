"""Dense reference scoring for the post-comparison mechanism checks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import checks, inventory, route_checks, route_predict, scores
from . import mechanism_maps as mm
from .design import SEEDS
from .files import read, save, verify
from .resampling import certificate, indices, lotmean
from .route_inputs import ORDER
from .route_score import counts

ARMS = mm.EXTRA


def run(a, panel):
    root = a.frames / panel
    rows, rgb = inventory.load(root)
    n = len(rows)
    assert n == len(rgb)
    query = a.queries / panel
    sites, ans = checks.get(query, route_checks.NAME, rows)
    locked = read(a.ledger / "seal.json")
    info = route_predict.headers(a.frames, a.queries, panel)
    verify(a.truth / panel / "sealed.json", read(root / "index.json")["reference"])
    ids = read(a.truth / panel / "sealed.json")
    group = np.array([r["lot"] for r in rows])
    lots = group.max() + 1
    boot = indices(panel, lots)
    records = {s: {k: np.zeros((lots, 2, 65536), dtype=np.int64) for k in ARMS} for s in SEEDS}
    eligible = np.array([r["h"] * r["w"] - 128 for r in rows], dtype=np.int64)
    diff = np.zeros((len(SEEDS), len(ARMS), n), dtype=np.float64)
    missed = np.zeros_like(diff, dtype=np.int64)
    within = np.zeros_like(diff, dtype=np.float64)
    positive = np.zeros(n, dtype=np.int64)
    dest = a.out / "mechanism" / panel
    dest.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(a.workers) as worker:
        for tag, sl in route_predict.blocks(rows):
            key = panel + "/" + tag
            verify(a.ledger / (key + ".json"), locked[key])
            heading = dict(info, start=sl.start, stop=sl.stop)
            store, audits_by_seed = mm.load_block(a, panel, tag, heading)

            def measured(i, start=sl.start):
                return counts(a.truth, panel, rows[i], ids, sites[i], ans[i], i == start)

            y = list(worker.map(measured, range(sl.start, sl.stop)))
            for j, b in enumerate(y):
                positive[sl.start + j] = b[0].sum()
            for s in SEEDS:
                audits = audits_by_seed[str(s)]
                for im, k in enumerate(ARMS):
                    z = store.fetch(k + "_" + str(s))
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
                        diff[s, im, i] = estimate[k] - m
            print(panel, sl.stop, n, flush=True)
    np.savez_compressed(dest / "support.npz", lot=group, eligible=eligible, positive=positive)
    with np.load(a.out / "routing" / panel / "support.npz") as original:
        for name, ref in (("lot", group), ("eligible", eligible), ("positive", positive)):
            np.testing.assert_array_equal(original[name], ref)
    table = []
    for s in SEEDS:
        for im, k in enumerate(ARMS):
            h = records[s][k]
            pooled = h.sum(0)
            metrics = scores.summary(pooled)
            assert pooled.sum() == eligible.sum() and metrics["pos"] == positive.sum()
            assert metrics["miss"] == missed[s, im].sum()
            rate, cert = certificate(h, boot)
            np.testing.assert_allclose(rate[0], metrics["r1"], atol=1e-13, rtol=0)
            values = dict(**cert, hist=pooled, actual=missed[s, im], within=within[s, im])
            metrics["within"] = within[s, im].sum() / positive.sum()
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
    parser = mm.paths(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("truth", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--panels", nargs="+", choices=ORDER, default=ORDER)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    for name in args.panels:
        run(args, name)
