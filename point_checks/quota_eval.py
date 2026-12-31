"""Numerical replay and scoring for the fixed-count secondary analysis."""

import argparse
from pathlib import Path

import numpy as np

from . import checks, evaluation, observations
from .design import PRIMARY, SEEDS
from .files import array_digest, file_sha, read, save, seq, verify
from .summarize import check_stats, report_errors, write
from .tabulate import Tally

BUDGETS = (32, 128)
ARMS = ("stratum", "twofold", "unrestricted", "profile_unet", "prior")


def key(n, s):
    return f"count-{n}-0-s{s}-quota"


def score(paths, panel):
    paths.seal()
    rows = paths.eligible(panel)
    v = observations.area_data(rows)
    source = paths.run / "quota" / panel
    dense = observations.read_truth(paths, panel)
    prior = evaluation.raw_maps(paths.source / panel, "prior")
    lots = np.array([r["lot"] for r in rows])
    root = paths.outputs / panel / "quota"
    for n in BUDGETS:
        tag = f"count-{n}-0"
        loc, replies = checks.get(source, tag, rows)
        truth = observations.counts(rows, dense, loc, replies)
        label = np.array([int(y.sum()) for y in replies])
        layout = np.load(source / (tag + ".npy"), mmap_mode="r")
        assert array_digest(layout) == checks.index(source, "sites")[tag]["layout"]
        for plan, item in zip(layout, loc, strict=True):
            assert np.array_equal(plan.ravel()[item.cell], np.arange(n))
        for s in SEEDS:
            path = root / key(n, s)
            path.mkdir(exist_ok=True, parents=True)
            log = paths.run / "quota_ledger" / panel / key(n, s)
            maps = paths.maps / "quota" / panel / key(n, s)
            record = read(log / "complete.json")
            assert record["task"]["index"] == file_sha(paths.source / panel / "index.json")
            group = {k: Tally(rows, lot=lots) for k in ARMS}
            reports = []
            for sl in seq(len(rows), evaluation.CHUNK):
                part = "%05d" % sl.start
                base = evaluation.automatic(prior[sl])[0]
                stream, b = evaluation.map_block(log, maps, part, record["blocks"][part])
                reports.extend(b)
                for k, m in group.items():
                    selected = base if k == "prior" else stream.fetch(k)
                    m.add(sl.start, truth[sl], selected, base)
            stats = {}
            for k, m in group.items():
                item, arrays = m.finish(panel)
                if k in ("stratum", "twofold", "unrestricted"):
                    arrays.update(
                        evaluation.pack_audit(
                            reports, k, m.cells, np.full(len(rows), n), label, v
                        )
                    )
                target = path / (k + ".npz")
                np.savez_compressed(target, **arrays)
                item.update(sha=file_sha(target))
                stats[k] = item
            save(path / "summary.json", stats)
            print(panel, key(n, s), len(rows), flush=True)
        np.savez_compressed(root / (tag + ".npz"), hits=label, **evaluation.native_rates(truth))


def collect(root, panel):
    path = root / "survey" / panel
    with np.load(path / "ids.npz") as values:
        lot = values["lot"]
        count = values["eligible"]
        pos = values["positive"]
    maps, estimates = [], []
    for n in BUDGETS:
        with np.load(path / "quota" / f"count-{n}-0.npz") as a:
            hits = a["hits"]
            tally = np.stack((a["positive"], a["negative"]), 1)
        np.testing.assert_array_equal(tally[:, 0] + hits, pos)
        np.testing.assert_array_equal(tally.sum(1) + n, count)
        for s in SEEDS:
            folder = path / "quota" / key(n, s)
            head = read(folder / "summary.json")
            for method in ARMS:
                info = head[method]
                file = folder / (method + ".npz")
                verify(file, info["sha"])
                meta = dict(panel=panel, n=n, seed=s, method=method)
                with np.load(file) as data:
                    x = data["movement"].astype(np.int64)
                    np.testing.assert_array_equal(tally, x.sum(2))
                    check_stats(info["all"], data["hist"], x)
                    maps.append(
                        dict(**meta, images=len(lot), hits=int(hits.sum()), **info["all"])
                    )
                    if "miss" in data.files:
                        np.testing.assert_array_equal(data["miss"], x[:, 0, :2].sum(1))
                        for row in report_errors(count, lot, data):
                            if method == "unrestricted":
                                if row["estimator"] == "estimate":
                                    row["estimator"] = "reuse"
                            estimates.append(dict(**meta, **row))
    write(path / "reports" / "fixed_maps.csv", maps)
    write(path / "reports" / "fixed_estimates.csv", estimates)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "folder",
        type=Path,
        help="Study work folder for scoring, statistics directory for --report",
    )
    p.add_argument("--report", action="store_true")
    p.add_argument("--maps", type=Path)
    p.add_argument("--panels", nargs="+", default=PRIMARY)
    a = p.parse_args()
    for name in a.panels:
        if a.report:
            collect(a.folder, name)
        else:
            score(observations.Paths(a.folder, a.maps), name)
