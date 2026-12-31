"""Image-only site selection, a separate response service, and sealed sparse records."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .design import DATASETS, PRIMARY, SEEDS, Plan, schemes
from .files import array_digest, file_sha, read, save, verify
from .panels import Archive
from .proposal import Locations, areas, cell_ids, choose, probability


def plans(panel):
    yield from ((plan.tag(), "prior", plan) for plan in schemes(panel))
    if panel in PRIMARY:
        for seed in SEEDS:
            yield ("alt" + str(seed), "alt" + str(seed), Plan(128, 0))


def locations(panel, r, z, settings):
    shape = (r["h"], r["w"])
    size = areas(shape)
    out = {}
    designs = {}
    for tag, plan in settings:
        d = plan.n, plan.rule
        if d not in designs:
            designs[d] = probability(z, size, *d)
        out[tag] = choose(shape, designs[d], plan.key(panel, r["uid"]))
    return out


def sitepack(rows):
    ends = np.cumsum([0] + [len(r.pixel) for r in rows], dtype=np.int64)
    return dict(
        ends=ends,
        pixel=np.concatenate([r.pixel for r in rows]),
        pi=np.concatenate([r.pi for r in rows]),
        split=np.concatenate([r.split for r in rows]),
    )


def pack_sites(directory, panel, workers=6):
    """Receive image shapes, hash IDs and frozen logits. Write native coordinates."""
    root = directory / panel
    verify(root / "index.json", read(directory / "photo_seal.json")[panel])
    rows = read(root / "index.json")["rows"]
    selected = defaultdict(list)
    for tag, name, plan in plans(panel):
        selected[name].append((tag, plan))
    path = root / "sites"
    path.mkdir(exist_ok=True)
    seals = {}
    for name, modes in selected.items():
        info = read(root / (name + ".json"))
        verify(root / "index.json", info["index"])
        z = np.load(root / (name + ".npy"), mmap_mode="r")
        if array_digest(z) != info["values"]:
            raise IOError("Prior mismatch")
        assert len(rows) == len(z) == info["n"]
        with ThreadPoolExecutor(workers) as pool:
            res = list(
                pool.map(
                    lambda i, values=z, group=modes: locations(
                        panel, rows[i], values[i], group
                    ),
                    range(len(rows)),
                )
            )
        for tag, plan in modes:
            a = sitepack([d[tag] for d in res])
            n = len(a["pixel"])
            np.savez(path / (tag + ".npz"), **a)
            seals[tag] = dict(
                count=n,
                prior=info["values"],
                index=info["index"],
                sha=file_sha(path / (tag + ".npz")),
            )
            print(panel, tag, n, round(n / len(rows), 2), flush=True)
        del res, z
    save(root / "sites.json", seals)


def make_seal(root, stage, panels):
    record = {}
    for k in panels:
        table = read(root / k / (stage + ".json"))
        assert set(table) == {t for t, _, _ in plans(k)}
        record[k] = file_sha(root / k / (stage + ".json"))
    dest = root / (stage + "_seal.json")
    save(dest, record)
    print(stage, len(record), file_sha(dest), flush=True)


def index(root, stage):
    verify(root / (stage + ".json"), read(root.parent / (stage + "_seal.json"))[root.name])
    return read(root / (stage + ".json"))


def flat(root, tag, meta):
    item = meta[tag]
    path = root / "sites" / (tag + ".npz")
    verify(path, item["sha"])
    verify(root / "index.json", item["index"])
    with np.load(path, allow_pickle=False) as values:
        return {k: values[k] for k in values.files}


def answer(directory, panel, raw):
    """Read just the selected replies into sparse output lists, in location order.

    Raster decoding of a provider file stays within Archive. No map or estimator
    is run in the process that opens references.
    """
    root = directory / panel
    seals = index(root, "sites")
    path = root / "answers"
    path.mkdir(exist_ok=True)
    rows = read(root / "index.json")["rows"]
    packs = {k: flat(root, k, seals) for k in seals}
    offsets = {k: v["ends"] for k, v in packs.items()}
    loc = {k: v["pixel"] for k, v in packs.items()}
    out = {k: np.empty(len(v), dtype=np.uint8) for k, v in loc.items()}
    with Archive(raw, panel, verify=True) as arc:
        for i, r in enumerate(rows):
            bounds = {k: slice(v[i], v[i + 1]) for k, v in offsets.items()}
            allpoints = np.concatenate([v[bounds[k]] for k, v in loc.items()])
            value = arc.at(r, allpoints)
            assert len(value) == len(allpoints) and np.isin(value, [0, 1]).all()
            start = 0
            for k in loc:
                j = bounds[k]
                end = start + j.stop - j.start
                out[k][j] = value[start:end]
                start = end
            assert start == len(allpoints)
    records = {}
    for k, v in out.items():
        dest = path / (k + ".npy")
        np.save(dest, v)
        records[k] = dict(sites=seals[k]["sha"], count=len(v), sha=file_sha(dest))
    save(root / "answers.json", records)
    print(panel, len(out), "lists issued", flush=True)


def get(root, tag, rows):
    sites, answers = index(root, "sites"), index(root, "answers")
    pack = flat(root, tag, sites)
    source = root / "answers" / (tag + ".npy")
    if answers[tag]["sites"] != sites[tag]["sha"]:
        raise ValueError("Reply locations mismatch")
    verify(source, answers[tag]["sha"])
    y = np.load(source, allow_pickle=False)
    end = pack["ends"]
    assert len(rows) + 1 == len(end) and end[0] == 0 and end[-1] == len(y)
    loc, labels = [], []
    for i, r in enumerate(rows):
        part = slice(end[i], end[i + 1])
        shape = r["h"], r["w"]
        pixel = pack["pixel"][part]
        loc.append(
            Locations(
                shape, pixel, cell_ids(shape, pixel), pack["pi"][part], pack["split"][part]
            )
        )
        labels.append(y[part])
    return loc, labels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["sites", "seal-sites", "answers", "seal-answers"])
    p.add_argument("surveys", type=Path)
    p.add_argument("--datasets", type=Path)
    p.add_argument("--panels", nargs="+", default=DATASETS)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    if a.action.startswith("seal-"):
        make_seal(a.surveys, a.action[5:], a.panels)
        return
    for panel in a.panels:
        if a.action == "sites":
            pack_sites(a.surveys, panel, a.workers)
        elif a.action == "answers":
            answer(a.surveys, panel, a.datasets)


if __name__ == "__main__":
    main()
