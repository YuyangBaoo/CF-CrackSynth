"""Archive readers for the prospective panel. Ignore unrelated data products."""
import io
import json
from pathlib import PurePosixPath as Key
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from point_checks.files import read, verify, digest

ORDER = ("airport", "a12", "xu", "brazil")
TOTAL = dict(airport=2262, a12=80, xu=1000, brazil=2235)


class Source:
    def __init__(self, root, panel, verify_archive=True):
        self.panel = panel
        archive = root / (panel + ".zip")
        self.sums = None
        if panel == "xu":
            self.sums = read(root / "xu.json")
        elif verify_archive:
            lines = (root.parent / "frozen.sha256").read_text().splitlines()
            hashes = {p: h for h,p in (r.split() for r in lines)}
            verify(archive, hashes["sources/" + archive.name])
        self.z = ZipFile(archive)
        if panel == "brazil":
            inner = self.z.read("Dataset/Cracks-and-Potholes-in-Road-Images.zip")
            self.z.close()
            self.z = ZipFile(io.BytesIO(inner))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.z.close()

    def content(self, name):
        raw = self.z.read(name)
        if self.sums is not None:
            assert digest(raw) == self.sums[name]
        return raw

    def pairs(self):
        z = self.z
        names = set(z.namelist())
        assert len(names) == len(z.namelist())
        pairs = []
        for k in sorted(names):
            p = Key(k)
            stem = p.stem
            if self.panel == "airport" and p.parent.name == "train_images" and k.endswith(".jpg"):
                label = p.parent.parent / "train_masks" / (stem + "_mask.jpg")
                group = stem.rsplit("_", 2)[0]
            elif self.panel == "a12" and "/NHA12D_dataset/" in k and p.parent.name == "Raw_images" and k.endswith(".jpg"):
                label = p.parent.parent / "Masks" / (stem + ".png")
                group = p.parent.parent.name
            elif self.panel == "brazil" and k.endswith("_RAW.jpg"):
                label = k[:-7] + "CRACK.png"
                group = "_".join(stem.split("_")[1:4])
            elif self.panel == "xu" and k.startswith("mydata/RGB/") and k.endswith(".png"):
                label = "mydata/JSON/" + stem + ".json"
                group = "series-%03d" % ((int(stem) - 1) // 32)
            else:
                continue
            assert str(label) in names, (k, str(label))
            pairs.append(dict(panel=self.panel, image=k, label=str(label), group=group))
        assert len(pairs) == len({v["label"] for v in pairs}) == TOTAL[self.panel]
        return pairs

    def photo(self, row):
        with Image.open(io.BytesIO(self.content(row["image"]))) as im:
            return im.convert("RGB")

    def polygons(self, row):
        a = json.loads(self.content(row["label"]).decode("utf-8-sig"))
        assert (a["imageHeight"], a["imageWidth"]) == (row["h"], row["w"])
        return a["shapes"]

    def reference(self, row):
        if self.panel == "xu":
            canvas = Image.new("1", (row["w"], row["h"]))
            draw = ImageDraw.Draw(canvas)
            for s in self.polygons(row):
                assert str(s["label"]).strip() == "1" and s["shape_type"] == "polygon"
                assert len(s["points"]) >= 3
                draw.polygon([tuple(q) for q in s["points"]], fill=1)
            y = np.asarray(canvas)
        else:
            with Image.open(io.BytesIO(self.content(row["label"]))) as im:
                if self.panel == "a12":
                    palette = im.getcolors(3)
                    assert palette and all(c in {(0, 0, 0), (84, 105, 77), (191, 156, 138)}
                                           for n, c in palette)
                    y = np.any(np.asarray(im) != 0, axis=2)
                else:
                    v = np.asarray(im.convert("L"))
                    y = (v > 0) if v.max() <= 1 else (v >= 128)
        assert y.shape == (row["h"], row["w"])
        return y.astype(np.uint8)

    def at(self, row, pos):
        return self.reference(row).ravel()[pos]
