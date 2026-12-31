"""Exactly 128 checks per photograph for the shared-mask experiment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import checks, fixed_run
from .files import file_sha, read, save, verify
from .route_inputs import ORDER

SIZE = 128
NAME = fixed_run.tag(SIZE)


def seal(queries, kind):
    seals = {}
    for panel in ORDER:
        f = queries / panel / (kind + ".json")
        assert set(read(f)) == {NAME}
        seals[panel] = file_sha(f)
    out = queries / (kind + "_seal.json")
    save(out, seals)
    print(kind, file_sha(out), flush=True)


def raw(truth, panel, item, keys):
    f = truth / panel / (str(item["key"]) + ".npz")
    verify(f, keys[str(item["key"])])
    with np.load(f) as rd:
        return rd["y"]


def answer(truth, queries, panel, workers):
    path = queries / panel
    info = read(path / "index.json")
    verify(truth / panel / "sealed.json", info["reference"])
    ids = read(truth / panel / "sealed.json")
    meta = checks.index(path, "sites")
    pack = checks.flat(path, NAME, meta)
    assert np.all(np.diff(pack["ends"]) == SIZE)
    positions = pack["pixel"].reshape(-1, SIZE)
    assert len(positions) == len(info["rows"])

    def respond(i):
        x = positions[i]
        y = raw(truth, panel, info["rows"][i], ids)
        return (y[x // 8] >> (7 - x % 8).astype(np.uint8)) & 1

    with ThreadPoolExecutor(workers) as pool:
        data = np.stack(list(pool.map(respond, range(len(positions))))).ravel()
    assert data.dtype == np.uint8 and np.isin(data, [0, 1]).all()
    out = path / "answers" / (NAME + ".npy")
    out.parent.mkdir(exist_ok=True)
    np.save(out, data)
    save(
        path / "answers.json",
        {NAME: dict(sites=meta[NAME]["sha"], count=len(data), sha=file_sha(out))},
    )
    print(panel, len(data), "readings", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["sites", "answers"])
    p.add_argument(
        "source", type=Path, help="Images and priors for sites, reference service for answers"
    )
    p.add_argument("queries", type=Path)
    p.add_argument("--workers", type=int, default=8)
    opt = p.parse_args()
    for panel in ORDER:
        if opt.stage == "sites":
            fixed_run.request(opt.source, opt.queries, panel, opt.workers, sizes=(SIZE,))
        else:
            answer(opt.source, opt.queries, panel, opt.workers)
    seal(opt.queries, opt.stage)
