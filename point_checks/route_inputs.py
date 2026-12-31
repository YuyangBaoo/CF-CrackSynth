"""Read paired photographs, verify native annotation codes and isolate the references.

Archive names are never used as destination paths. The reference store is needed
only for the sparse reading service and, after prediction sealing, for scoring.
"""

import argparse
import io
import json
import re
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from pathlib import PurePosixPath as Name

import numpy as np
from PIL import Image, ImageOps

from .extend_screen import original
from .fetch import checked
from .fetch_routing import catalog
from .files import array_digest, file_sha, read, save, verify
from .history import color_key, sketch

ORDER = ("dam", "cali", "metu")
NFILES = (1500, 920, 458)
CAL = {
    (0, 0, 0),
    (250, 50, 83),
    (61, 245, 61),
    (42, 125, 209),
    (245, 147, 49),
    (115, 51, 128),
    (250, 250, 55),
}
DAM = {(0, 0, 0), (255, 0, 0), (0, 0, 255)}


def natural(s):
    return tuple(int(i) if i.isdigit() else i.casefold() for i in re.split(r"(\d+)", s))


def acquire(root, panel):
    rec = next(r for r in catalog() if r["panel"] == panel)
    path = root / panel / rec["file"]
    checked(path, rec)
    objects = {}
    if panel == "metu":
        import libarchive

        with libarchive.file_reader(str(path)) as items:
            for a in items:
                if a.isfile:
                    k = a.pathname
                    assert (
                        k not in objects
                        and a.size < 64 * 2**20
                        and re.fullmatch(r"(BW|rgb)/[0-9]+\.(jpg|JPG)", k)
                    )
                    data = b"".join(a.get_blocks())
                    assert len(data) == a.size
                    objects[k] = data
    else:
        with zipfile.ZipFile(path) as z:
            for item in z.infolist():
                if item.is_dir():
                    continue
                k = item.filename
                assert item.file_size < 64 * 2**20 and k not in objects
                if Name(k).suffix.lower() in (".jpg", ".png", ".json"):
                    objects[k] = z.read(item)
    return objects


def identify(panel, objects):
    records = []
    for k in objects:
        f = Name(k)
        if f.suffix.lower() != ".jpg" or f.parent.name in ("BW",):
            continue
        x = dict(panel=panel, image=k, group=f.stem, source=panel)
        if panel == "dam":
            sub = f.parent.parent
            assert f.parent.name == "Images"
            x.update(
                label=str(sub / "Labels" / "Mask" / (f.stem + "_mask.png")),
                meta=str(sub / "Labels" / "Pascal VOC" / (f.stem + ".json")),
                source=sub.name,
            )
        elif panel == "cali":
            assert f.parent.name == "IMAGES" and f.stem[-2:] in ("_i", "_d")
            x.update(
                label="ANOTATION/" + f.stem + ".png",
                group=f.stem[:-2],
                source=f.stem.split("_")[0],
            )
        elif panel == "metu":
            assert f.parent.name == "rgb"
            x.update(label="BW/" + f.stem + ".jpg")
        records.append(x)
    records.sort(key=lambda r: natural(r["image"]))
    assert len(records) == NFILES[ORDER.index(panel)]
    assert len({r["label"] for r in records}) == len(records)
    return records


def mask(r, objects):
    panel = r["panel"]
    with Image.open(io.BytesIO(objects[r["label"]])) as m:
        if panel == "metu":
            assert m.getexif().get(274, 1) == 1
        if m.size != (r["w"], r["h"]):
            r.update(reason="unaligned", maskwidth=m.width, maskheight=m.height)
            return
        if panel == "metu":
            # The native binary alpha map was released with JPEG compression.
            return np.asarray(m.convert("L")) >= 128
        assert m.mode == "RGB"
        colors = {v for _, v in (m.getcolors(64) or [])}
        if not colors or not colors.issubset(DAM if panel == "dam" else CAL):
            r.update(reason="unknown-palette", colors=sorted(colors))
            return
        red = m.getchannel("R")
        if panel == "dam":
            # Segmentation annotation, Fig. 3(c) and Fig. 7 of Gharehbaghi et al.
            info = json.loads(objects[r["meta"]])
            assert info["image"]["file_name"] == Name(r["image"]).name
            labels = {int(a["category_id"]) for a in info["annotations"]}
            assert labels.issubset({0, 1})
            assert ((255, 0, 0) in colors) == (0 in labels)
            assert ((0, 0, 255) in colors) == (1 in labels)
            return np.asarray(red) == 255
        a = np.asarray(red)
        return (a == 250) & (np.asarray(m.getchannel("G")) == 50) | (a == 61)


def prepare(root, out, truth, panel, workers):
    objects = acquire(root, panel)
    rows = identify(panel, objects)
    store = truth / panel
    store.mkdir(exist_ok=True, parents=True)

    def examine(pair):
        index, r = pair
        if r["label"] not in objects:
            r["reason"] = "missing-label"
            return None
        with Image.open(io.BytesIO(objects[r["image"]])) as src:
            if panel == "metu":
                r["orientation"] = src.getexif().get(274, 1)
                im = ImageOps.exif_transpose(src).convert("RGB")
            else:
                im = src.convert("RGB")
        x = np.asarray(im.resize((256, 256), Image.Resampling.BILINEAR))
        r.update(h=im.height, w=im.width, uid=color_key(im), grid=array_digest(x), key=index)
        sm = sketch(im)
        del im
        v = mask(r, objects)
        if v is None:
            return None
        a = np.packbits(v, axis=None)
        f = store / f"{index}.npz"
        np.savez_compressed(f, y=a)
        return (x, sm, file_sha(f))

    with ThreadPoolExecutor(workers) as pool:
        output = list(pool.map(examine, enumerate(rows)))
    keep = [r for r in rows if "reason" not in r]
    lost = [r for r in rows if "reason" in r]
    print(
        panel, len(keep), "excluded", Counter(r["reason"] for r in lost), lost[:2], flush=True
    )
    x, sm, hashes = zip(*(item for item in output if item is not None))
    save(store / "sealed.json", {str(r["key"]): h for r, h in zip(keep, hashes, strict=True)})
    folder = out / panel
    folder.mkdir(exist_ok=True, parents=True)
    np.save(folder / "x.npy", np.stack(x))
    np.save(folder / "t.npy", np.stack(sm))
    save(
        folder / "before.json",
        dict(
            rows=keep,
            excluded=lost,
            reference=file_sha(store / "sealed.json"),
            images=file_sha(folder / "x.npy"),
            sketch=file_sha(folder / "t.npy"),
        ),
    )


def consecutive(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    lots = min(len(groups), max(1, round(len(rows) / 32)))
    mid = np.array([len(v) for v in groups.values()])
    loc = (np.cumsum(mid) - mid / 2) * lots / len(rows)
    for v, k in zip(groups.values(), loc, strict=True):
        for r in v:
            r["lot"] = int(k)
    assert {r["lot"] for r in rows} == set(range(lots))
    return lots


def screen(base, out, previous, ext, *, index=None):
    if index is None:
        index = original(previous, ext)
    seals = {}
    for panel in ORDER:
        folder = base / panel
        data = read(folder / "before.json")
        rows, lost = data["rows"], data["excluded"]
        verify(folder / "x.npy", data["images"])
        verify(folder / "t.npy", data["sketch"])
        sm = np.load(folder / "t.npy")
        x = np.load(folder / "x.npy", mmap_mode="r")
        which = index.accept(rows, sm)
        use = [rows[j] for j in which]
        lost.extend(r for r in rows if r.get("reason"))
        lots = consecutive(use)
        grid = x[which]
        assert all(r["grid"] == array_digest(a) for r, a in zip(use, grid, strict=True))
        dest = out / panel
        dest.mkdir(exist_ok=True, parents=True)
        np.save(dest / "rgb.npy", grid)
        save(
            dest / "index.json",
            dict(
                panel=panel,
                grid=array_digest(grid),
                rows=use,
                excluded=lost,
                reference=data["reference"],
            ),
        )
        seals[panel] = file_sha(dest / "index.json")
        print(
            panel,
            len(use),
            len(set(r["group"] for r in use)),
            lots,
            Counter(r["reason"] for r in lost),
            Counter(r["source"] for r in use),
            seals[panel],
            flush=True,
        )
    save(out / "photo_seal.json", seals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    q = p.add_subparsers(dest="step", required=True)
    a = q.add_parser("prepare")
    for n in ("data", "cache", "truth"):
        a.add_argument(n, type=Path)
    a.add_argument("--workers", type=int, default=6)
    a.add_argument("--panels", nargs="+", choices=ORDER, default=ORDER)
    b = q.add_parser("screen")
    for n in ("cache", "out", "previous", "extra"):
        b.add_argument(n, type=Path)
    v = p.parse_args()
    if v.step == "prepare":
        for panel in v.panels:
            prepare(v.data, v.cache, v.truth, panel, v.workers)
    else:
        screen(v.cache, v.out, v.previous, v.extra)
