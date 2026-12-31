"""Select median gains and losses for reproducible, full-frame comparisons.

Use the first independent 128 draw with fit 0. Among annotated positive
photographs in each primary collection use the nearest median of positive
or negative Dice changes at zero compared with Guided U-Net. Break ties
by the decoded photograph identifier. No raw images are redistributed.
"""

import argparse
from pathlib import Path

import numpy as np

from . import checks
from .design import PRIMARY
from .evaluation import CHUNK, FIRST, jobpath, label, map_block
from .files import read, verify
from .history import color_key
from .observations import Paths
from .panels import Archive
from .proposal import cell_ids
from .summarize import write

PAIR = ("profile_unet", "shared")
TASK = (FIRST, 0, "main", PAIR)


def select(root, k):
    source = root / "survey" / k
    with np.load(source / "ids.npz") as raw:
        ids = raw["uid"]
    out = source / "measures" / label(*TASK[:3])
    records = read(out / "summary.json")
    counts = {}
    for method in PAIR:
        path = out / (method + ".npz")
        verify(path, records[method]["sha"])
        with np.load(path) as raw:
            m = raw["movement"].astype(np.int64)
            tp = m[:, 0, 2:].sum(1)
            fp = m[:, 1, 2:].sum(1)
            fn = m[:, 0, :2].sum(1)
            dice = (2 * tp) / np.maximum(2 * tp + fp + fn, 1)
            counts[method] = dict(tp=tp, fp=fp, fn=fn, dice=dice)
    base, corrected = (counts[s] for s in PAIR)
    actual = base["tp"] + base["fn"]
    np.testing.assert_array_equal(actual, corrected["tp"] + corrected["fn"])
    delta = corrected["dice"] - base["dice"]
    examples = []
    for sign in (1, -1):
        choices = np.flatnonzero((actual > 0) & (sign * delta > 1.0e-12))
        if not len(choices):
            continue
        mid = float(np.median(delta[choices]))
        i = int(min(choices, key=lambda t: (abs(float(delta[t]) - mid), str(ids[t]))))
        record = dict(
            panel=k,
            fit=0,
            draw=0,
            kind="gain" if sign == 1 else "loss",
            index=i,
            uid=str(ids[i]),
            candidates=len(choices),
            median=mid,
            change=delta[i],
        )
        for name, c in counts.items():
            record.update({name + "_" + key: v[i] for key, v in c.items()})
        examples.append(record)
    return examples


def export(run, maps, output, records):
    paths = Paths(run, maps)
    paths.seal()
    output.mkdir(parents=True, exist_ok=True)
    for k in PRIMARY:
        rows = paths.eligible(k)
        loc, y = checks.get(paths.source / k, FIRST, rows)
        log, where = jobpath(paths, k, TASK)
        blocks = read(log / "complete.json")["blocks"]
        with Archive(paths.raw, k, False) as src:
            for item in records:
                if item["panel"] != k:
                    continue
                i = item["index"]
                start = i - (i % CHUNK)
                key = "%05d" % start
                data, _ = map_block(log, where, key, blocks[key])
                r = rows[i]
                photo = src.photo(r)
                assert color_key(photo) == r["uid"] == item["uid"]
                ref = src.reference(r)
                assert np.array_equal(ref.ravel()[loc[i].pixel], y[i])
                checked = np.zeros_like(ref, dtype=bool)
                checked.ravel()[loc[i].pixel] = True
                result = dict(
                    rgb=np.asarray(photo),
                    reference=ref,
                    checked=checked,
                    cells=loc[i].cell,
                    uid=r["uid"],
                    panel=k,
                    filename=r["image"],
                )
                grid = cell_ids(ref.shape)
                for method in PAIR:
                    z = data.fetch(method)[i - start]
                    result[method] = z
                    pred = z.ravel()[grid] >= 0
                    for name, mask in [
                        ("tp", pred & ref),
                        ("fp", pred & ~ref),
                        ("fn", ~pred & ref),
                    ]:
                        assert int((mask & ~checked).sum()) == item[method + "_" + name]
                np.savez_compressed(output / (k + "_" + item["kind"] + ".npz"), **result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("statistics", type=Path)
    p.add_argument("--maps", type=Path)
    p.add_argument("--private", type=Path)
    a = p.parse_args()
    rows = sum([select(a.statistics, k) for k in PRIMARY], [])
    write(a.statistics / "reports" / "examples.csv", rows)
    if a.private is not None:
        export(a.statistics.parent, a.maps, a.private, rows)
    print(len(rows), "median examples")


if __name__ == "__main__":
    main()
