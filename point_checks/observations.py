"""Independent dense-reference reconciliation after every prediction job is sealed.

Store exact positive area by native-to-grid cell, rather than a downsampled
binary mask. Reconcile every reply, including rare repeats in a common cell.
"""

import argparse
from pathlib import Path

import numpy as np

from . import checks
from .design import DATASETS, PRIMARY
from .files import array_digest, file_sha, read, save, verify
from .panels import Archive
from .proposal import areas, cell_ids, tile_sum


class Paths:
    def __init__(self, run, maps, extra=False):
        self.run, self.maps = run, maps
        self.extra = extra
        self.source = run / ("size41" if extra else "surveys")
        self.primary = run / ("extra_ledger" if extra else "ledger")
        self.extra_jobs = run / "aux_ledger"
        self.small = run / "eight"
        self.outputs = run / "statistics" / ("resolution" if extra else "survey")
        self.mapdir = maps / ("extra" if extra else "major")
        self.more = maps / "diagnostics"
        self.raw = run / "datasets"

    def eligible(self, panel):
        if panel not in (("dense",) if self.extra else DATASETS):
            raise KeyError(panel)
        root = self.source / panel
        verify(root / "index.json", read(self.source / "photo_seal.json")[panel])
        return read(root / "index.json")["rows"]

    def diagnostics(self, panel):
        return not self.extra and panel in PRIMARY

    def seal(self):
        """Require all stage records before full reference access."""
        receipt = {}
        for name in (
            "ledger",
            "extra_ledger",
            "aux_ledger",
            "quota_ledger",
            "decoder_ledger",
            "decoder_extra_ledger",
        ):
            p = self.run / name / "map_seal.json"
            rec = read(p)
            if not rec:
                raise ValueError("No maps")
            for key, sha in rec.items():
                q = (
                    (p.parent / key).with_suffix(".json")
                    if key.endswith("/screen")
                    else p.parent / key / "complete.json"
                )
                verify(q, sha)
            receipt[name] = file_sha(p)
        return receipt


def groups(paths, panel):
    yield paths.source / panel
    if paths.diagnostics(panel):
        yield paths.small / panel
        yield paths.run / "quota" / panel


def area_data(rows):
    return np.asarray([int(r["h"]) * int(r["w"]) for r in rows], np.int64)


def screen(paths, panel):
    p = paths.extra_jobs / panel
    meta = read(p / "screen.json")
    verify(p / "screen.npz", meta["sha"])
    verify(paths.source / panel / "index.json", meta["index"])
    with np.load(p / "screen.npz") as result:
        bits = result["bits"]
    assert array_digest(bits) == meta["bits"]
    return bits


def unpack(v):
    return np.unpackbits(v, axis=-1).reshape(*v.shape[:-1], 256, 256).astype(bool)


def prepare(paths, panel):
    seals = paths.seal()
    rows = paths.eligible(panel)
    out = paths.outputs / panel
    out.mkdir(exist_ok=True, parents=True)
    active = {}
    for path in groups(paths, panel):
        for tag in checks.index(path, "answers"):
            assert tag not in active
            active[tag] = checks.get(path, tag, rows)
    shapes = {}
    sums = np.empty((len(rows), 256, 256), np.uint8)
    count = 0
    has_screen = paths.diagnostics(panel)
    if has_screen:
        bits = screen(paths, panel)
        table = np.zeros((len(rows), 6, 3), np.int64)
    with Archive(paths.raw, panel) as archive:
        for i, r in enumerate(rows):
            y = archive.reference(r)
            check = y.shape
            if check not in shapes:
                shapes[check] = (cell_ids(check), areas(check))
            idx, size = shapes[check]
            positive = tile_sum(y, idx).astype(np.int64)
            if size.max() > 255 or not np.all(positive <= size):
                raise OverflowError(check)
            assert positive.sum() == y.sum() and size.sum() == y.size
            sums[i] = positive
            for tag, (sites, replies) in active.items():
                if not np.array_equal(y.ravel()[sites[i].pixel], replies[i]):
                    raise ValueError(("Reply mismatch", tag, r["uid"]))
                count += len(replies[i])
            if has_screen:
                ok = unpack(bits[i])
                vs = np.concatenate([ok, ok.all(0, keepdims=True)])
                table[i, :, 0] = vs.reshape(6, -1) @ size.ravel()
                table[i, :, 1] = vs.reshape(6, -1) @ positive.ravel()
                table[i, :, 2] = positive.sum()
    np.save(out / "positive.npy", sums)
    if has_screen:
        np.savez_compressed(out / "teachers.npz", counts=table)
    identity = dict(
        panel=panel,
        stages=seals,
        positive=array_digest(sums),
        items=len(rows),
        reconciled=count,
    )
    save(out / "reference.json", identity)
    print("References and sparse reads reconciled", panel, len(rows), count, flush=True)


def read_truth(paths, panel):
    folder = paths.outputs / panel
    meta = read(folder / "reference.json")
    t = np.load(folder / "positive.npy", mmap_mode="r")
    if meta["positive"] != array_digest(t):
        raise IOError("Unexpected native area table")
    return t


def counts(rows, positive, loc, y):
    """Retain all uninspected native pixels within a cell, irrespective of other replies."""
    t = np.empty((len(rows), 2, 256, 256), dtype=np.uint8)
    t[:, 0] = positive
    sizes = {}
    n = len(rows)
    assert len(loc) == len(y) == n
    for i, (a, l) in enumerate(zip(loc, y, strict=True)):
        h, w = rows[i]["h"], rows[i]["w"]
        assert a.shape == (h, w)
        if a.shape not in sizes:
            sizes[a.shape] = areas(a.shape).astype(np.uint8)
        t[i, 1] = sizes[a.shape] - t[i, 0]
        # Subtract one native pixel per check. Indices in the grid may repeat.
        good = np.asarray(l, dtype=bool)
        for j, m in enumerate((good, ~good)):
            np.subtract.at(t[i, j].ravel(), a.cell[m], 1)
        assert t[i, 0].sum() + int(l.sum()) == positive[i].sum()
        assert t[i].sum() + len(a.cell) == h * w
    return t


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("maps", type=Path)
    p.add_argument("--extra", action="store_true")
    p.add_argument("--panels", nargs="+", default=DATASETS)
    a = p.parse_args()
    for k in a.panels:
        prepare(Paths(a.run, a.maps, a.extra), k)
