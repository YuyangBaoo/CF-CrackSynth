"""Dataset readers for publicly released photographs and crack annotations.

Archive members are read into memory. No archive member is executed or extracted.
"""

import io
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from pathlib import PurePosixPath as Name

import numpy as np
from PIL import Image, ImageDraw

from .fetch import catalog, checked


def photo_id(path):
    return Name(path).name.split(".rf.")[0]


def group_names(rows):
    """Use visible camera time runs, video IDs and named flight series when available."""
    sessions = defaultdict(list)
    for r in rows:
        s = photo_id(r["image"])
        t = re.match(r"^(.*?)(20[0-9]{6})[_-]([0-9]{6})", s)
        if t:
            prefix, day, clock = t.groups()
            tm = 3600 * int(clock[:2]) + 60 * int(clock[2:4]) + int(clock[4:6])
            sessions[prefix + day].append((tm, r))
        elif s.startswith("VID-"):
            r["group"] = re.split(r"-[0-9]+_jpg$", s)[0]
        elif re.search(r"20[0-9]{6}-WA", s):
            r["group"] = s.split("-WA")[0]
    for name, seq in sessions.items():
        last = None
        for tm, r in sorted(seq, key=lambda item: item[0]):
            if last is None or tm - last > 120:
                start = tm
            r["group"] = name + "_" + str(start)
            last = tm


class Archive:
    def __init__(self, root, panel, verify=True):
        self.panel = panel
        files = [r for r in catalog() if r["panel"] == panel]
        self.archives = {}
        for r in files:
            p = Path(root) / panel / r["file"]
            if verify:
                checked(p, r)
            if p.suffix == ".zip":
                self.archives[p.name] = zipfile.ZipFile(p)
        self.images = next(iter(self.archives.values()))
        self.masks = self.archives.get("masks.zip", self.images)
        self.names = sorted(
            n for n in self.images.namelist() if not n.endswith("/") and "__MACOSX/" not in n
        )
        self.objects = defaultdict(list)
        if panel == "afri":
            meta = json.loads(self.images.read("train/_annotations.coco.json"))
            self.coco = {"train/" + r["file_name"]: r for r in meta["images"]}
            assert {c["id"] for c in meta["categories"] if c["name"] == "Cracks"} == {1}
            for a in meta["annotations"]:
                if a["category_id"] != 1 or a["iscrowd"]:
                    raise ValueError("Unknown COCO encoding")
                self.objects[a["image_id"]].append(a["segmentation"])

    def __enter__(self):
        return self

    def __exit__(self, *args):
        for f in self.archives.values():
            f.close()

    def index(self):
        rows = []
        excluded = []
        panel = self.panel
        labels = {Name(n).stem: n for n in self.names if n.endswith(".txt") and "/labels/" in n}
        if panel == "aero":
            assert len(labels) == len([n for n in self.names if n.endswith(".txt")])
            assert re.search(rb"0:\s*grieta", self.images.read("Crack_segmentation/data.yaml"))

        def add(im, lbl, split="", group=""):
            rows.append(dict(image=im, label=lbl, split=split, group=group))

        for n in self.names:
            base = Name(n)
            if panel == "afri" and n in self.coco:
                add(n, "train/_annotations.coco.json")
            elif panel == "dense" and "_image/" in n and n.endswith(".png"):
                add(n, n.replace("_image/", "_mask/"), base.parent.name.split("_")[0])
            elif panel == "fresh" and "/images/" in n and n.lower().endswith(".jpg"):
                add(n, n.replace("/images/", "/masks/")[:-4] + ".png", base.parent.name)
            elif panel == "pave" and n.startswith("images/") and n.endswith(".jpg"):
                add(n, "masks/" + base.stem + ".png")
            elif panel == "mixed" and "_image/" in n and n.endswith(".jpg"):
                add(
                    n,
                    n.replace("_image/", "_mask/")[:-4] + "_mask.png",
                    base.parent.name.split("_")[0],
                )
            elif panel == "aero" and "/images/" in n and n.endswith(".jpg"):
                if base.stem not in labels:
                    excluded.append(dict(image=n, reason="missing-polygon-file"))
                    continue
                group = re.sub(r"_[0-9]{5,}_jpg$", "", photo_id(n))
                add(n, labels[base.stem], base.parent.parent.name, group)
        if panel in ("afri", "fresh", "aero"):
            seen = {}
            order = {"test": 0, "val": 1, "valid": 1, "train": 2, "": 3}
            for r in sorted(rows, key=lambda r: (order[r["split"]], r["image"])):
                k = photo_id(r["image"])
                if k in seen:
                    excluded.append(dict(r, reason="variant", match=seen[k]["image"]))
                else:
                    seen[k] = r
            rows = sorted(seen.values(), key=lambda r: r["image"])
        if panel == "afri":
            group_names(rows)
        assert (
            len(rows) + len(excluded)
            == dict(afri=1000, dense=510, fresh=659, pave=1300, mixed=1200, aero=1300)[panel]
        )
        return rows, excluded

    def photo(self, r):
        with Image.open(io.BytesIO(self.images.read(r["image"]))) as im:
            return im.convert("RGB")

    def check(self, r):
        shape = (r["w"], r["h"])
        if self.panel == "afri":
            item = self.coco[r["image"]]
            assert shape == (item["width"], item["height"]) and len(self.objects[item["id"]])
        elif self.panel == "aero":
            assert self.masks.getinfo(r["label"]).file_size > 0
        else:
            with self.masks.open(r["label"]) as fp, Image.open(fp) as im:
                if im.size != shape:
                    if self.panel != "dense":
                        raise ValueError(("Size mismatch", r["image"], shape, im.size))
                    r.update(
                        reason="unconfirmed-registration",
                        label_width=im.width,
                        label_height=im.height,
                    )

    def reference(self, r):
        if self.panel == "afri":
            from pycocotools import mask as coco

            item = self.coco[r["image"]]
            pieces = [p for polygons in self.objects[item["id"]] for p in polygons]
            m = coco.merge(coco.frPyObjects(pieces, r["h"], r["w"]))
            y = coco.decode(m).astype(bool)
        elif self.panel == "aero":
            im = Image.new("L", (r["w"], r["h"]))
            draw = ImageDraw.Draw(im)
            scale = np.array([r["w"], r["h"]])
            for line in self.masks.read(r["label"]).decode("utf-8-sig").splitlines():
                if not line.strip():
                    continue
                cls, *xy = line.split()
                if cls != "0" or len(xy) < 6:
                    raise ValueError("Invalid crack polygon")
                points = np.array(xy, dtype=float).reshape(-1, 2)
                if not np.isfinite(points).all():
                    raise ValueError("Nonfinite coordinates")
                points = np.clip(np.rint(points * scale), 0, scale - 1).astype(int)
                draw.polygon([tuple(pt) for pt in points.tolist()], fill=1)
            y = np.asarray(im, dtype=bool)
        else:
            with Image.open(io.BytesIO(self.masks.read(r["label"]))) as im:
                v = np.asarray(im)
                if v.ndim == 3:
                    if not ((v[..., 0] == v[..., 1]) & (v[..., 1] == v[..., 2])).all():
                        raise ValueError("Multicolour reference")
                    v = v[..., 0]
                if self.panel == "mixed":
                    assert np.all((v >= 0) & (v <= 4))
                    y = v == 1
                else:
                    assert np.all((v == 0) | (v == 255) | (v == 1)), r["label"]
                    y = v > 0
        if y.shape != (r["h"], r["w"]):
            raise ValueError("Shape mismatch")
        return np.ascontiguousarray(y, dtype=bool)

    def at(self, r, pixels):
        """Only the specified native replies leave the mask reader."""
        return self.reference(r).ravel()[pixels].astype(np.uint8)
