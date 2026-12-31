"""Extend the original screen to include all first-wave photographs and the 41 alternate registrations."""

import argparse
from pathlib import Path

import numpy as np

from .design import DATASETS
from .files import read, verify
from .inventory import Earlier, contents
from .panels import Archive


def extend(surveys, datasets, path):
    keys = []
    grids = []
    sketches = []
    for panel in DATASETS:
        meta = surveys / panel / "index.json"
        verify(meta, read(surveys / "photo_seal.json")[panel])
        index = read(meta)
        rows = index["rows"] + [
            r for r in index["excluded"] if r.get("reason") == "unconfirmed-registration"
        ]
        with Archive(datasets, panel) as ar:
            for r in rows:
                info, _, sm = contents(ar, r)
                assert info["uid"] == r["uid"] and info["grid"] == r["grid"]
                keys.append(info["uid"])
                grids.append(info["grid"])
                sketches.append(sm)
        print(panel, len(rows), flush=True)
    assert len(keys) == 4884
    np.savez_compressed(path, uid=keys, grid=grids, sketch=np.stack(sketches))


def original(previous, ext):
    index = Earlier(previous)
    with np.load(ext) as a:
        assert len(a["uid"]) == 4884
        for k, v in zip(a["uid"].tolist(), a["grid"].tolist(), strict=True):
            name = "first/" + k
            index.ids.append(name)
            index.original[k] = name
            index.grid[v] = name
        index.T = np.vstack([index.T, a["sketch"]])
        assert len(index.ids) == len(index.T)
    return index


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("surveys", "datasets", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    extend(a.surveys, a.datasets, a.out)
