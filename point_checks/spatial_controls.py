"""Post-score completion of structural metrics on the primary first-draw ablations."""

import argparse
import time
from pathlib import Path

import numpy as np

from .checks import get
from .design import ABLATIONS, PRIMARY, SEEDS
from .evaluation import CHUNK, FIRST, automatic, jobpath, map_block, raw_maps
from .files import read, save, seq
from .observations import Paths
from .overview import collate
from .panels import Archive
from .proposal import GRID, cell_ids
from .scores import combine, far, geometry
from .summarize import write

REPEATED = {
    "main": ("most", "quarter", "flipped"),
    "controls": ABLATIONS,
    "normalized": ("fixed64", "unit"),
}


def spatial(paths, panel, stride=1, index=0):
    paths.seal()
    rows = paths.eligible(panel)
    loc, y = get(paths.source / panel, FIRST, rows)
    out = paths.outputs / panel / "control_parts"
    out.mkdir(exist_ok=True, parents=True)
    z = raw_maps(paths.source / panel, "prior")
    jobs = {}
    for s in SEEDS:
        for role, names in {
            **REPEATED,
            **({"sam": ("guided", "points")} if s == 0 else {}),
        }.items():
            log, maps = jobpath(paths, panel, (FIRST, s, role, ()))
            jobs[s, role] = (log, maps, read(log / "complete.json")["blocks"], names)
    start = time.monotonic()
    with Archive(paths.raw, panel, False) as arc:
        for j, v in enumerate(seq(len(rows), CHUNK)):
            if j % stride != index:
                continue
            key = "%05d" % v.start
            dest = out / (key + ".npz")
            if dest.exists():
                with np.load(dest) as f:
                    assert f["prior"].shape == (v.stop - v.start, 2, 8)
                continue
            codes = {"prior": automatic(z[v])[0]}
            for (s, role), (log, maps, b, names) in jobs.items():
                block, _ = map_block(log, maps, key, b[key])
                codes.update({method + "_" + str(s): block.fetch(method) for method in names})
            counts = {name: [] for name in codes}
            for i in range(v.start, v.stop):
                ref = arc.reference(rows[i])
                assert np.array_equal(ref.ravel()[loc[i].pixel], y[i])
                keep = far(np.ones((GRID, GRID), dtype=bool), loc[i].cell)
                distant = keep.ravel()[cell_ids(ref.shape)]
                for name, a in codes.items():
                    counts[name].append(geometry(ref, a[i - v.start], loc[i], distant=distant))
            tmp = dest.with_suffix(".partial.npz")
            np.savez_compressed(tmp, **{name: np.stack(ls) for name, ls in counts.items()})
            tmp.replace(dest)
            print(panel, v.stop, round(time.monotonic() - start, 1), flush=True)


def merge(paths, panel):
    dest = paths.outputs / panel
    counts = {}
    for v in seq(len(paths.eligible(panel)), CHUNK):
        with np.load(dest / "control_parts" / ("%05d.npz" % v.start)) as f:
            for key in f.files:
                assert len(f[key]) == v.stop - v.start
                counts.setdefault(key, []).append(f[key])
    pooled = {key: np.concatenate(a) for key, a in counts.items()}
    assert len(pooled) == 3 + len(SEEDS) * sum(map(len, REPEATED.values()))
    for ix, name in enumerate(("shape_controls", "shape_controls_far")):
        table = {k: v[:, ix] for k, v in pooled.items()}
        np.savez_compressed(dest / (name + ".npz"), **table)
        save(dest / (name + ".json"), {key: combine(v) for key, v in table.items()})


def report(root):
    for key, suffix in [("shape_controls", ""), ("shape_controls_far", "_far")]:
        rows = []
        for panel in PRIMARY:
            folder = root / "survey" / panel
            with (
                np.load(folder / (key + ".npz")) as data,
                np.load(folder / ("spatial" + suffix + ".npz")) as ref,
            ):
                np.testing.assert_array_equal(data["prior"], ref["prior"])
                assert set(ref.files) & set(data.files) == {"prior"}
                for a in (data, ref):
                    for arm in a.files:
                        if arm == "prior" and a is data:
                            continue
                        label, s = arm.rsplit("_", 1) if arm != "prior" else ("prior", "-1")
                        rows.append(
                            dict(method=label, seed=int(s), panel=panel, **combine(a[arm]))
                        )
        write(root / "reports" / (key + "_by_fit.csv"), rows)
        write(root / "reports" / (key + ".csv"), collate(rows, ("method",)))
        print("Extra spatial check", key, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("maps", type=Path)
    p.add_argument("--panels", nargs="+", default=PRIMARY, choices=PRIMARY)
    p.add_argument("--shard", type=int, nargs=2, default=[0, 1])
    p.add_argument("--merge", action="store_true")
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if args.report:
        report(args.run / "statistics")
        raise SystemExit
    for k in args.panels:
        paths = Paths(args.run, args.maps)
        if args.merge:
            merge(paths, k)
        else:
            spatial(paths, k, args.shard[1], args.shard[0])
