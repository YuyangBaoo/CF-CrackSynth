"""Rebuild the fixed roster from provider archives, without legacy images.

Use the recorded overlap decisions for replication, including three matches
to earlier studies. Use inventory.py with the older exclusion bank to repeat
the independent overlap search. The two workflows must yield the same IDs.
"""

import argparse
from pathlib import Path

import numpy as np

from .design import DATASETS, worklots
from .files import array_digest, digest, file_sha, read, save
from .inventory import contents
from .panels import Archive

HERE = Path(__file__).resolve().parent / "seals"
MATCH = ("near", "equal-rgb", "equal-grid")


def member(r):
    return digest(r["image"].encode("utf8"))


def export(primary, output):
    data = {}
    for k in DATASETS:
        info = read(primary / k / "index.json")
        matches = {}
        for r in info["excluded"]:
            if r["reason"] in MATCH:
                matches[member(r)] = {
                    j: r[j] for j in ["reason", "match", "similarity"] if j in r
                }
        data[k] = matches
    save(output, data)


def store(output, panel, rows, excluded, imgs, frozen, reset=True):
    if reset:
        lots = worklots(panel, rows)
        for r in rows:
            r["lot"] = lots[r["uid"]]
    path = output / panel
    path.mkdir(exist_ok=True, parents=True)
    x = np.stack(imgs)
    data = dict(panel=panel, rows=rows, excluded=excluded, grid=array_digest(x))
    save(path / "index.json", data)
    key = file_sha(path / "index.json")
    if key != frozen[panel]["photo"]:
        raise ValueError("Roster digest mismatch for " + panel)
    np.save(path / "rgb.npy", x)
    print(panel, len(rows), key, flush=True)
    return key


def rebuild(raw, output, extra):
    primary = output / "surveys"
    fixed = read(HERE / "inputs.json")
    overlaps = read(HERE / "matches.json")
    primary_seals = {}
    for k in DATASETS:
        with Archive(raw, k) as ar:
            rows, excluded = ar.index()
            chosen = []
            rgb = []
            unknown = []
            matched = []
            extra_rgb = []
            for r in rows:
                info, x, _ = contents(ar, r)
                r.update(info, panel=k)
                if not r.get("group"):
                    r["group"] = r["uid"]
                ar.check(r)
                if r.get("reason"):
                    assert k == "dense"
                    unknown.append(r)
                    extra_rgb.append(x)
                elif member(r) in overlaps[k]:
                    r.update(overlaps[k][member(r)])
                    matched.append(r)
                else:
                    chosen.append(r)
                    rgb.append(x)
            assert len(matched) == len(overlaps[k])
            primary_seals[k] = store(
                primary, k, chosen, excluded + unknown + matched, rgb, fixed["survey"]["panels"]
            )
            if k == "dense" and extra:
                for r in unknown:
                    r.pop("reason")
                    r.update(
                        rgb_height=r["h"],
                        rgb_width=r["w"],
                        h=r["label_height"],
                        w=r["label_width"],
                    )
                counts = np.bincount([r["lot"] for r in chosen])
                for r in sorted(unknown, key=lambda r: r["uid"]):
                    v = int(counts.argmin())
                    r["lot"] = v
                    counts[v] += 1
                folder = output / "size41"
                h = store(
                    folder, k, unknown, [], extra_rgb, fixed["resolution"]["panels"], False
                )
                save(folder / "photo_seal.json", {k: h})
    save(primary / "photo_seal.json", primary_seals)
    assert file_sha(primary / "photo_seal.json") == fixed["survey"]["digests"]["photo"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--extra", action="store_true")
    a = p.parse_args()
    rebuild(a.raw, a.output, a.extra)
