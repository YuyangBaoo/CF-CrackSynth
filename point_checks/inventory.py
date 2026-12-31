"""Construct the photo-only overlap screen, blind identifiers and work lots."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from .design import CUTOFF, DATASETS, HISTORIC, worklots
from .files import array_digest, file_sha, read, save, seq
from .history import color_key, sketch
from .panels import Archive


class Earlier:
    def __init__(self, index):
        with np.load(index, allow_pickle=False) as d:
            ids = d["ids"].tolist()
            assert len(ids) == 17870 and array_digest(d["small"]) == HISTORIC
            self.original = {v: i for v, i in zip(d["digest"].tolist(), ids) if v}
            self.grid = {v: i for v, i in zip(d["grid"].tolist(), ids) if v}
            self.ids = ids
            self.T = d["small"]
        with Path(__file__).with_name("view_order.csv").open(encoding="utf8", newline="") as f:
            for row in csv.DictReader(f):
                self.grid[row["rgb256"]] = row["uid"]

    def score(self, sm):
        """Rotate and reflect queries. The row and column sides are 24 pixels."""
        block = sm.reshape(-1, 24, 24)
        aug = np.stack(
            [np.rot90(b, n, axes=(1, 2)) for b in (block, block[:, ::-1]) for n in range(4)], 1
        )
        return (aug.reshape(-1, 576) @ self.T.T).reshape(len(sm), 8, -1).max(1)

    def accept(self, rows, sm):
        prior = len(self.ids)
        take = []
        # Append candidates for within-panel comparisons. Later candidates can
        # only match prior panels and already accepted earlier photographs.
        self.T = np.vstack((self.T, sm))
        seen = np.zeros(len(rows), bool)
        for v in seq(len(rows), 48):
            sims = self.score(sm[v])
            for i, s in enumerate(sims, start=v.start):
                s[prior:][~seen] = -np.inf
                j = int(s.argmax())
                r = rows[i]
                j0 = self.original.get(r["uid"])
                j1 = self.grid.get(r["grid"])
                if j0:
                    r.update(reason="equal-rgb", match=j0)
                elif j1:
                    r.update(reason="equal-grid", match=j1)
                elif s[j] > CUTOFF:
                    r.update(reason="near", match=self.ids[j], similarity=float(s[j]))
                else:
                    seen[i] = True
                    key = r["panel"] + "/" + r["uid"]
                    self.original[r["uid"]] = key
                    self.grid[r["grid"]] = key
                    take.append(i)
                self.ids.append(r["panel"] + "/" + r["uid"])
        self.ids = self.ids[:prior] + [self.ids[prior + i] for i in take]
        self.T = np.vstack((self.T[:prior], sm[take]))
        return take


def contents(archive, record):
    im = archive.photo(record)
    h, w = im.height, im.width
    x = np.asarray(im.resize((256, 256), Image.Resampling.BILINEAR), dtype="uint8")
    return dict(uid=color_key(im), grid=array_digest(x), h=h, w=w), x, sketch(im)


def prepare(root, out, previous, panels=DATASETS):
    index = Earlier(previous)
    seals = {}
    for panel in panels:
        path = out / panel
        path.mkdir(parents=True, exist_ok=True)
        with Archive(root, panel) as ar:
            rows, excluded = ar.index()
            signals = [contents(ar, r) for r in rows]
            for r, (info, _, _) in zip(rows, signals, strict=True):
                r.update(info, panel=panel)
                if not r.get("group"):
                    r["group"] = r["uid"]
                ar.check(r)
            excluded.extend(r for r in rows if r.get("reason"))
            signals = [s for r, s in zip(rows, signals, strict=True) if not r.get("reason")]
            rows = [r for r in rows if not r.get("reason")]
        if not rows:
            raise ValueError("Empty candidate list " + panel)
        keep = index.accept(rows, np.stack([entry[2] for entry in signals]))
        used = [rows[i] for i in keep]
        lots = worklots(panel, used)
        for r in used:
            r["lot"] = lots[r["uid"]]
        excluded += [r for r in rows if r.get("reason")]
        x = np.stack([signals[i][1] for i in keep])
        np.save(path / "rgb.npy", x)
        meta = dict(panel=panel, rows=used, excluded=excluded, grid=array_digest(x))
        save(path / "index.json", meta)
        seals[panel] = file_sha(path / "index.json")
        print(
            panel,
            len(used),
            "removed",
            Counter(r["reason"] for r in excluded),
            "partitions",
            Counter(r["split"] for r in used),
            "lots",
            len(set(lots.values())),
            "groups",
            len(set(r["group"] for r in used)),
            seals[panel],
            flush=True,
        )
        del x, signals
    save(out / "photo_seal.json", seals)


def load(path):
    root = path.parent
    seals = read(root / "photo_seal.json")
    if file_sha(path / "index.json") != seals[path.name]:
        raise IOError("Bad index digest")
    info = read(path / "index.json")
    rgb = np.load(path / "rgb.npy", mmap_mode="r")
    if array_digest(rgb) != info["grid"]:
        raise IOError("Bad photo grid")
    return info["rows"], rgb


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("datasets", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    prepare(args.datasets, args.output, args.previous)
