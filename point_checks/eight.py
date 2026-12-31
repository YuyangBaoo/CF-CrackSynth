"""Secondary eight-check stress test. Preserve main array and list identities."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile

import numpy as np

from .checks import answer, locations, sitepack
from .design import PRIMARY, Plan
from .files import array_digest, file_sha, read, save, verify

SMALL = tuple(Plan(8, k) for k in range(3))


def generate(source, dest, panel, workers):
    root = source / panel
    target = dest / panel
    path = target / "sites"
    path.mkdir(parents=True, exist_ok=True)
    verify(root / "index.json", read(source / "photo_seal.json")[panel])
    copyfile(root / "index.json", target / "index.json")
    rows = read(target / "index.json")["rows"]
    raw = np.load(root / "prior.npy", mmap_mode="r")
    header = read(root / "prior.json")
    assert header["values"] == array_digest(raw) and header["index"] == file_sha(
        target / "index.json"
    )
    modes = [(p.tag(), p) for p in SMALL]
    with ThreadPoolExecutor(workers) as pool:
        sets = list(
            pool.map(lambda i: locations(panel, rows[i], raw[i], modes), range(len(rows)))
        )
    table = {}
    for tag, _ in modes:
        a = sitepack([row[tag] for row in sets])
        np.savez(path / (tag + ".npz"), **a)
        n = len(a["pixel"])
        table[tag] = dict(
            count=n,
            prior=header["values"],
            index=header["index"],
            sha=file_sha(path / (tag + ".npz")),
        )
        print(panel, tag, n, "zero checks", int((np.diff(a["ends"]) == 0).sum()), flush=True)
    save(target / "sites.json", table)


def run(args):
    if args.action == "sites":
        for panel in PRIMARY:
            generate(args.surveys, args.output, panel, args.workers)
    if args.action == "answers":
        for panel in PRIMARY:
            answer(args.output, panel, args.datasets)
    seals = {k: file_sha(args.output / k / (args.action + ".json")) for k in PRIMARY}
    dest = args.output / (args.action + "_seal.json")
    save(dest, seals)
    print(args.action, file_sha(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["sites", "answers"])
    p.add_argument("surveys", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--datasets", type=Path)
    p.add_argument("--workers", type=int, default=6)
    run(p.parse_args())
