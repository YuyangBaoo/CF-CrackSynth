"""Secondary checks of native centerline and boundary agreement on routed maps.

To avoid repeatedly skeletonizing megapixels of background, compute predictions
component by component on the aligned native lattice. Verify the calculation
against the full-raster implementation for one photograph in every block.
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from . import checks, priors, route_checks, route_predict, scores
from .audit import quantize
from .design import SEEDS
from .files import read, verify
from .proposal import GRID
from .route_inputs import ORDER
from .route_maps import NAMES

WINDOW = np.ones((3, 3), bool)


def xy(bits, valid):
    q = np.argwhere(bits & valid)
    return q


def nearby(a, b, r):
    if len(a) == 0 or len(b) == 0:
        return 0
    v, _ = cKDTree(b).query(a, distance_upper_bound=r + 1e-6)
    return int((v <= r).sum())


class Record:
    def __init__(self, y, loc):
        im = np.ascontiguousarray(y, dtype=np.bool_)
        h, w = im.shape
        self.y = im
        self.valid = np.ones((h, w), bool)
        self.valid.ravel()[loc.pixel] = False
        self.rad = max(1, round(2 * np.sqrt(im.size) / GRID))
        coord = lambda n: (2 * np.arange(n) + 1) * GRID // (2 * n)
        self.row, self.col = coord(h), coord(w)
        self.a, self.b = [
            np.searchsorted(axis, np.arange(GRID + 1)) for axis in [self.row, self.col]
        ]
        self.edges = xy(im & ~ndi.binary_erosion(im, structure=WINDOW), self.valid)
        self.skel = xy(skeletonize(im), self.valid)
        self.tree = cKDTree(self.edges) if len(self.edges) else None

    def segments(self, pred):
        pieces, n = ndi.label(pred, structure=WINDOW)
        for ix, sl in enumerate(ndi.find_objects(pieces), 1):
            rows, cols = sl
            i, j = self.a[rows.start], self.a[rows.stop]
            k, l = self.b[cols.start], self.b[cols.stop]
            tile = pieces[sl] == ix
            mask = tile[np.ix_(self.row[i:j] - rows.start, self.col[k:l] - cols.start)]
            yield mask, (slice(i, j), slice(k, l)), (i, k)

    def compare(self, code):
        pred = code >= 0
        assert np.min(np.diff(self.a)) > 0 and np.min(np.diff(self.b)) > 0
        ty, tx = self.skel.T
        cover = int(pred[self.row[ty], self.col[tx]].sum())
        sk = 0
        hit = 0
        edge = []
        for m, box, origin in self.segments(pred):
            take = self.valid[box]
            s = skeletonize(m) & take
            sk += s.sum()
            hit += (s & self.y[box]).sum()
            e = xy(m & ~ndi.binary_erosion(m, structure=WINDOW), take)
            edge.append(e + np.asarray(origin)[None, :])
        ep = np.concatenate(edge) if edge else np.empty((0, 2), np.int64)
        forward = 0
        if len(ep) and self.tree is not None:
            d, _ = self.tree.query(ep, distance_upper_bound=self.rad + 1e-6)
            forward = int((d <= self.rad).sum())
        backward = nearby(self.edges, ep, self.rad)
        return np.asarray(
            [hit, sk, cover, len(self.skel), forward, len(ep), backward, len(self.edges)],
            np.int64,
        )


def test():
    from .proposal import Locations

    gen = np.random.default_rng(921116)
    loc = Locations((489, 583), np.array([0, 12, 5303, 116767, 285086]), None, None, None)
    for scale in (0.0, 0.0003, 0.003, 0.018):
        y = ndi.binary_dilation(gen.random(loc.shape) < scale / 4, iterations=2)
        scan = Record(y, loc)
        x = gen.random((256, 256)) < scale
        x[:3, :3] = 1
        x[-1, -1] = 1
        z = np.where(ndi.binary_dilation(x, iterations=4), 1, -1)
        np.testing.assert_equal(scan.compare(z), scores.geometry(y, z, loc))
    print("Native component checks passed")


def part(task, a):
    panel, tag, sl = task
    dest = a.cache / panel / (tag + ".npz")
    key = panel + "/" + tag
    source = a.ledger / (key + ".json")
    checksum = read(a.ledger / "seal.json")[key]
    verify(source, checksum)
    if dest.is_file():
        with np.load(dest) as f:
            if f["sha"].item() == checksum:
                return key
    meta = read(a.frames / panel / "index.json")
    verify(a.truth / panel / "sealed.json", meta["reference"])
    ids = read(a.truth / panel / "sealed.json")
    rows = meta["rows"]
    sites, answers = checks.get(a.queries / panel, route_checks.NAME, rows)
    head = dict(route_predict.headers(a.frames, a.queries, panel), start=sl.start, stop=sl.stop)
    _, store = route_predict.checked(source, a.maps / key, head)
    prior = np.load(a.frames / panel / "prior.npy", mmap_mode="r")
    items = {"prior": quantize(np.asarray(prior[sl], dtype=np.float32).mean(1))}
    items.update({k: store.fetch(k) for k in store.seals})
    values = {name: [] for name in items}
    for offset, i in enumerate(range(sl.start, sl.stop)):
        raw = route_checks.raw(a.truth, panel, rows[i], ids)
        loc = sites[i]
        y = np.unpackbits(raw, count=int(np.prod(loc.shape))).reshape(loc.shape)
        np.testing.assert_array_equal(y.ravel()[loc.pixel], answers[i])
        rec = Record(y, loc)
        for name, maps in items.items():
            v = rec.compare(maps[offset])
            if offset == 0 and (name == "return_0" or i == 0):
                np.testing.assert_array_equal(v, scores.geometry(y, maps[offset], loc))
            values[name].append(v)
    tmp = dest.with_suffix(".part.npz")
    np.savez_compressed(tmp, sha=np.asarray(checksum), **values)
    tmp.replace(dest)
    print(key, flush=True)
    return key


def merge(tasks, a):
    detail = []
    for panel in ORDER:
        summary = {}
        rows = read(a.frames / panel / "index.json")["rows"]
        for k in ("prior",) + NAMES:
            for s in SEEDS:
                name = k if k == "prior" else f"{k}_{s}"
                series = []
                for p, t, sl in tasks:
                    if p == panel:
                        with np.load(a.cache / panel / (t + ".npz")) as z:
                            series.append(z[name])
                data = np.concatenate(series)
                assert data.shape == (len(rows), 8)
                summary[name] = data
                detail.append(dict(panel=panel, method=k, seed=s, **scores.combine(data)))
        np.savez_compressed(a.save / (panel + "_shape.npz"), **summary)
    for p in ORDER + ("equal",):
        for k in ("prior",) + NAMES:
            used = [
                v
                for v in detail
                if v["method"] == k and v["seed"] in SEEDS and (v["panel"] == p or p == "equal")
            ]
            detail.append(
                dict(
                    panel=p,
                    method=k,
                    seed="mean",
                    **{u: np.mean([r[u] for r in used]) for u in ("cldice", "bf1")},
                )
            )
    with (a.save / "routing_shape.csv").open("w", encoding="utf8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(detail[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(detail)
    print("Checked", len(tasks), "blocks", len(detail), "summaries", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("frames", "queries", "ledger", "maps", "truth", "cache", "save", "receipt"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--workers", type=int, default=20)
    a = parser.parse_args()
    test()
    assert {
        k: h for r in read(a.receipt).values() for k, h in r["maps_and_estimates"].items()
    } == read(a.ledger / "seal.json")
    jobs = []
    a.save.mkdir(exist_ok=True, parents=True)
    for p in ORDER:
        (a.cache / p).mkdir(exist_ok=True, parents=True)
        priors.get(a.frames / p)
        data = read(a.frames / p / "index.json")["rows"]
        jobs.extend((p, k, sl) for k, sl in route_predict.blocks(data))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(partial(part, a=a), reversed(jobs)))
    merge(jobs, a)
