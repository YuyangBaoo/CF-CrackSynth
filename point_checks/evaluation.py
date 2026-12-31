"""Score every sealed map on native, uninspected pixels. No model is fitted."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import checks, decoder_config, observations
from .audit import quantize
from .design import ABLATIONS, COMPETITORS, DATASETS, MEASURES, PRIMARY, SEEDS
from .eight import SMALL
from .files import Maps, array_digest, digest, file_sha, read, save, seq, verify
from .observations import Paths
from .resampling import sequences
from .scores import far
from .tabulate import Tally

FIRST = "both-128-0"
CONTROLLED = (*MEASURES, *COMPETITORS)
CHUNK = 48


def label(tag, s, role):
    return f"{tag}-s{s}-{role}"


def tasks(panel, extra):
    """Return (tag, seed, role, field names) in fixed order, including untouched priors."""
    for tag, key, p in checks.plans(panel):
        if key == "prior":
            yield tag, 0, "automatic", ("prior", "central")
            for s in SEEDS:
                if p.secondary():
                    yield tag, s, "sampling", ("shared",)
                else:
                    names = CONTROLLED
                    if p.full() and panel in PRIMARY:
                        names = (*names, "flipped")
                    yield tag, s, "main", names
            if p.full():
                if panel in PRIMARY:
                    for s in SEEDS:
                        yield tag, s, "controls", ABLATIONS
                yield tag, 0, "sam", ("guided", "points")
                for s in SEEDS:
                    yield tag, s, decoder_config.ROLE, decoder_config.METHODS
        else:
            yield tag, int(key[-1]), "alternate", ("alternate", "realprior")
    if panel in PRIMARY and not extra:
        for s in SEEDS:
            yield FIRST, s, "normalized", ("fixed64", "unit")
        for plan in SMALL:
            yield plan.tag(), 0, "automatic", ("prior", "central")
            for s in SEEDS:
                yield plan.tag(), s, "eight", CONTROLLED


def jobpath(paths, panel, task):
    tag, s, role, _ = task
    more = role in ("normalized", "eight")
    stem = label(tag, s, role)
    if role == decoder_config.ROLE:
        k = "decoder_extra" if paths.extra else "decoder"
        return paths.run / (k + "_ledger") / panel / stem, paths.maps / k / panel / stem
    log = (paths.extra_jobs if more else paths.primary) / panel / stem
    archive = (paths.more if more else paths.mapdir) / panel / stem
    return log, archive


def prefix(task):
    return label(*task[:3])


def map_block(log, location, slug, identity):
    file = log / (slug + ".json")
    verify(file, identity)
    ref = read(file)
    stream = Maps(location / slug)
    stream.seals = ref["seals"]
    audit = []
    if "audit" in ref:
        import zstandard

        raw = zstandard.ZstdDecompressor().decompress(
            (log / (slug + ".audit.zst")).read_bytes()
        )
        assert digest(raw) == ref["audit"]
        audit = json.loads(raw)
    return stream, audit


def raw_maps(path, key):
    a = np.load(path / (key + ".npy"), mmap_mode="r")
    spec = read(path / (key + ".json"))
    verify(path / "index.json", spec["index"])
    assert array_digest(a) == spec["values"]
    return a


def automatic(z):
    f = z.astype("float32")
    return quantize(f.mean(1)), quantize(f[:, 2])


def native_rates(x):
    return dict(
        positive=x[:, 0].sum((1, 2), dtype=np.int64),
        negative=x[:, 1].sum((1, 2), dtype=np.int64),
    )


def pack_audit(reports, arm, cell, checks, hits, area):
    error_keys = sorted(reports[0][arm])
    matrix = np.array([[d[arm][k] for k in error_keys] for d in reports], np.float64)
    assert np.isfinite(matrix).all()
    for col, ref in [("checks", checks), ("hits", hits), ("sites", area)]:
        assert np.array_equal([v[col] for v in reports], ref)
    q = cell[:, 0].astype(np.int64)
    missed = q[:, 0] + q[:, 1]
    added = q[:, 2] - q[:, 1]
    return dict(audit_headers=np.array(error_keys), audit=matrix, miss=missed, gain=added)


class Context:
    def __init__(self, paths, panel):
        self.k = panel
        self.paths = paths
        self.out = paths.outputs / panel / "measures"
        self.out.mkdir(exist_ok=True)
        self.root = paths.source / panel
        self.rows = paths.eligible(panel)
        self.n = len(self.rows)
        self.sizes = observations.area_data(self.rows)
        self.lot = np.array([r["lot"] for r in self.rows], dtype=np.int64)
        self.ordered = sequences(panel, self.rows)
        self.positive = observations.read_truth(paths, panel)
        self.screens = observations.screen(paths, panel) if paths.diagnostics(panel) else None
        self.maps = {}
        self.tag = None
        np.savez_compressed(
            self.out.parent / "ids.npz",
            uid=np.array([r["uid"] for r in self.rows]),
            eligible=self.sizes,
            lot=self.lot,
            ordered=self.ordered,
            part=np.array([r["split"] for r in self.rows]),
            positive=self.positive.sum((1, 2), dtype=np.int64),
        )

    def set(self, tag):
        if tag == self.tag:
            return
        self.tag = tag
        folder = self.paths.small / self.k if tag.startswith("both-8-") else self.root
        loc, y = checks.get(folder, tag, self.rows)
        self.sites = loc
        self.replies = y
        self.counts = np.asarray([len(a.pixel) for a in loc], np.int64)
        self.hits = np.asarray([int(a.sum()) for a in y], np.int64)
        self.t = observations.counts(self.rows, self.positive, loc, y)
        self.far = None
        if tag == FIRST:
            self.far = np.stack([far(v, a.cell) for v, a in zip(self.t, loc, strict=True)])
        key = tag if tag.startswith("alt") else "prior"
        if key not in self.maps:
            self.maps[key] = raw_maps(self.root, key)
        self.prior = self.maps[key]
        rates = native_rates(self.t)
        np.savez_compressed(
            self.out.parent / (tag + ".npz"), checks=self.counts, hits=self.hits, **rates
        )
        assert np.array_equal(rates["positive"] + rates["negative"] + self.counts, self.sizes)

    def make(self, task, key):
        tag, s, role, names = task
        main = self.k in PRIMARY and not self.paths.extra
        regular = tag.startswith("both-")
        primary = main and tag.startswith("both-128-")
        ci = (
            main
            and regular
            and (
                key in ("shared", "profile_unet", "distance_unet", "half", "prior")
                or tag == FIRST
            )
        )
        consecutive = primary and key in ("shared", "profile_unet")
        screen = (
            (tag == FIRST)
            and main
            and key in ("shared", "profile_unet", "prior", "dec_direct", "late")
        )
        return Tally(
            self.rows,
            lot=self.lot if ci else None,
            consecutive=self.ordered if consecutive else None,
            far=tag == FIRST,
            screen=screen,
        )

    def measure(self, task):
        tag, s, role, names = task
        output = self.out / prefix(task)
        output.mkdir(exist_ok=True)
        if (output / "summary.json").exists():
            prior = read(output / "summary.json")
            assert set(prior) == set(names)
            for key, item in prior.items():
                verify(output / (key + ".npz"), item["sha"])
            return
        self.set(tag)
        tallies = {key: self.make(task, key) for key in names}
        log, maps = jobpath(self.paths, self.k, task)
        if role != "automatic":
            info = read(log / "complete.json")
            assert info["n"] == self.n
            assert info["task"]["index"] == file_sha(self.root / "index.json")
        reports = []
        for v in seq(self.n, CHUNK):
            slug = "%05d" % v.start
            first, central = automatic(self.prior[v])
            if role != "automatic":
                stock, audit = map_block(log, maps, slug, info["blocks"][slug])
                reports.extend(audit)
            buffered = self.far[v] if tag == FIRST else None
            risk = (
                observations.unpack(self.screens[v]).all(1)
                if tag == FIRST and self.screens is not None
                else None
            )
            for key, tally in tallies.items():
                if key in ("prior", "realprior"):
                    score = first
                elif key == "central":
                    score = central
                else:
                    score = stock.fetch(key)
                tally.add(v.start, self.t[v], score, first, buffered, risk)
        assert (
            (len(reports) == self.n)
            if role in ("main", "eight", decoder_config.ROLE)
            else not reports
        )
        results = {}
        for key, tally in tallies.items():
            stats, arrays = tally.finish(self.k)
            if (key in MEASURES or key in decoder_config.AUDITED) and reports:
                arrays.update(
                    pack_audit(reports, key, tally.cells, self.counts, self.hits, self.sizes)
                )
            dest = output / (key + ".npz")
            np.savez_compressed(dest, **arrays)
            stats["sha"] = file_sha(dest)
            results[key] = stats
        save(output / "summary.json", results)


def run(paths, k, i=0, n=1):
    paths.seal()
    c = Context(paths, k)
    start = time.monotonic()
    joblist = list(tasks(k, paths.extra))
    identities = {}
    for j, task in enumerate(joblist):
        if j % n != i:
            continue
        c.measure(task)
        key = prefix(task)
        identities[key] = file_sha(c.out / key / "summary.json")
        print(
            "Scored",
            k,
            j + 1,
            len(joblist),
            key,
            round(time.monotonic() - start, 1),
            flush=True,
        )
    save(c.out.parent / ("scores-%d-%d.json" % (i, n)), identities)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("maps", type=Path)
    p.add_argument("--panels", nargs="+", default=DATASETS)
    p.add_argument("--extra", action="store_true")
    p.add_argument("--shard", type=int, nargs=2, default=[0, 1])
    a = p.parse_args()
    for k in a.panels:
        run(Paths(a.run, a.maps, a.extra), k, *a.shard)
