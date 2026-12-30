"""Decode pinned providers in their stored orientation and preserve every positive native pixel.
This is upstream data assembly, without model inference. Write fresh folders only.
"""

from __future__ import annotations
import io, os, sys, json, hashlib, zipfile, collections, argparse, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageDraw
import screen_cohort as sc
from retrieve_cohort import sha, check
from native_scores import encode_mask, area


def get(p):
    return json.loads(Path(p).read_bytes())


def item(folder, group, digest):
    if sha("lock.json") != digest or sha("cohort.json") != get("lock.json")["cohort_sha256"]:
        raise ValueError("registration")
    path = Path(folder) / group
    names = {}
    for v in get("cohort.json"):
        if v["collection"] != group:
            continue
        file = path / v["name"]
        if not check(file, v):
            raise ValueError(("provider file", v["name"]))
        names[v["name"]] = file
    assert len(names) == {"nccd": 1, "uk": 2, "bridge": 976, "bridge_support": 64, "lsu": 3}[group]
    return names


def read_label(data):
    with Image.open(io.BytesIO(data)) as im:
        assert im.mode in ("L", "1", "P", "RGB", "RGBA", "LA", "I;16", "I"), im.mode
        if im.mode in ("RGBA", "LA"):
            assert im.getchannel("A").getextrema() == (255, 255)
        if im.mode in ("RGB", "RGBA"):
            r, g, b = im.convert("RGB").split()
            from PIL import ImageChops

            assert (
                not ImageChops.difference(r, g).getbbox()
                and not ImageChops.difference(r, b).getbbox()
            )
        if im.mode.startswith("I"):
            a = np.array(im)
        elif im.mode == "P" and im.getextrema()[1] <= 1:
            a = np.array(im)
        else:
            a = np.asarray(im.convert("L"))
        hi = int(a.max())
        if hi <= 1:
            code = "class"
            y = a == 1
        elif hi <= 255:
            code = "white8"
            y = a >= 128
        else:
            assert hi <= 65535
            code = "white16"
            y = a >= 32768
        return y, dict(
            mode=im.mode, encoding=code, levels=int(np.count_nonzero(np.bincount(a.reshape(-1))))
        )


def oriented(contents, size, allow_display=True):
    with Image.open(io.BytesIO(contents)) as im:
        cfg = dict(stored=im.size, orientation=int(im.getexif().get(274, 1)), adjusted=False)
        if im.size != size:
            assert allow_display
            viewed = ImageOps.exif_transpose(im)
            if viewed.size != size:
                raise ValueError(("unaligned", im.size, viewed.size, size))
            cfg["adjusted"] = True
            return viewed.convert("RGB"), cfg
        return im.convert("RGB"), cfg


def binary(uid, group, picture, label, metadata):
    y, desc = read_label(label)
    rgb, info = oriented(picture, y.shape[::-1])
    info.update(metadata)
    info["label"] = desc
    if group == "nccd":
        assert rgb.size == (224, 224)
    return sc.Input(uid, group, rgb, meta=info), y, None


def masonry(files):
    with (
        zipfile.ZipFile(files["masonry_crack_images.zip"]) as x,
        zipfile.ZipFile(files["masonry_crack_masks.zip"]) as y,
    ):
        tx = {Path(k).stem: k for k in x.namelist()}
        ty = {Path(k).stem.removesuffix("_mask"): k for k in y.namelist()}
        assert tx.keys() == ty.keys() and len(tx) == len(x.namelist()) == len(y.namelist()) == 100
        for k in sorted(tx):
            yield binary(k, "uk", x.read(tx[k]), y.read(ty[k]), dict(file=tx[k], mask=ty[k]))


def narrow(files):
    with zipfile.ZipFile(files["NCCD-PF_Dataset.zip"]) as z:
        root = "NCCD-PF_Dataset/Dataset_for_semantic_segmentation/"
        tx = {
            Path(k).stem: k
            for k in z.namelist()
            if k.startswith(root + "Images/") and k.endswith(".jpg")
        }
        ty = {
            Path(k).stem.replace("mask_", "image_", 1): k
            for k in z.namelist()
            if k.startswith(root + "Masks/") and k.endswith(".png")
        }
        assert tx.keys() == ty.keys() and len(tx) == 5388
        assert set(tx) == {f"image_{n}" for n in range(5388)}
        for k in sorted(tx):
            yield binary(k, "nccd", z.read(tx[k]), z.read(ty[k]), dict(file=tx[k], mask=ty[k]))


def bridge(records):
    corpus = get(records["samples.json"])["samples"]
    data = {
        Path(v["filepath"]).name: v
        for v in corpus
        if Path(v["filepath"]).name.startswith("dacl10k_v2_validation_")
    }
    assert set(records) == set(data) | {"samples.json"} and len(data) == 975
    del corpus
    for name, d in sorted(data.items()):
        h, w = [d["metadata"][k] for k in ("height", "width")]
        rgb, info = oriented(records[name].read_bytes(), (w, h))
        polygons = d["semseg_ground_truth_filled"]["polylines"]
        images = {k: Image.new("L", (w, h), 0) for k in ("Crack", "ACrack")}
        pen = {k: ImageDraw.Draw(v) for k, v in images.items()}
        outer = 0
        for p in polygons:
            label = p["label"]
            if label not in pen:
                continue
            assert p["closed"] and p["filled"] and len(p["points"]) == 1
            coords = p["points"][0]
            assert (
                all(len(row) == 2 for row in coords)
                and len(coords) >= 3
                and np.isfinite(coords).all()
            )
            xy = [(float(x) * w, float(y) * h) for x, y in coords]
            outer += sum(int(x < 0 or x >= w or y < 0 or y >= h) for x, y in xy)
            pen[label].polygon(xy, fill=1)
        y = np.asarray(images["Crack"]) > 0
        other = (np.asarray(images["ACrack"]) > 0) & ~y
        info.update(file=name, off_canvas_vertices=outer)
        yield sc.Input(name, "bridge", rgb, meta=info), y, other


def bridge_train(files):
    assert len(files) == 64 and all(k.startswith("dacl10k_v2_train_") for k in files)
    for name in sorted(
        files, key=lambda v: hashlib.sha256(("pairs/dec30/" + v).encode()).hexdigest()
    ):
        with Image.open(files[name]) as im:
            rgb = im.convert("RGB")
        yield sc.Input(name, "bridge_support", rgb, meta=dict(file=name))


def panel(dest, group, records, n):
    start = time.monotonic()
    folder = Path(dest) / group
    folder.mkdir(exist_ok=False, parents=True)
    schema = dict(x=(np.uint8, (256, 256, 3)), small=(np.float32, (576,)), hw=(np.int32, (2,)))
    if not group.endswith("_support"):
        schema["pos"] = (np.uint16, (256, 256))
    if group == "bridge":
        schema["void"] = (np.uint16, (256, 256))
    arrays = {
        k: np.lib.format.open_memmap(folder / (k + ".npy"), mode="w+", dtype=t, shape=(n,) + sh)
        for k, (t, sh) in schema.items()
    }
    manifest = []
    stat = collections.Counter()
    for j, obj in enumerate(records):
        if group.endswith("_support"):
            rec = obj
        else:
            rec, y, void = obj
            pos = encode_mask(y)
            stat["native_pos"] += int(pos.sum())
            stat["nonempty"] += int(pos.any())
            arrays["pos"][j] = pos
            tot = area(*rec.full_size)
            if void is not None:
                ignore = encode_mask(void)
                arrays["void"][j] = ignore
                assert ((pos.astype(np.int64) + ignore) <= tot).all()
                stat["ignored"] += int(ignore.sum())
            assert (pos <= tot).all()
        assert rec.collection == group
        arrays["x"][j] = rec.x
        arrays["hw"][j] = rec.full_size
        arrays["small"][j] = rec.small
        stat["native_area"] += int(np.prod(rec.full_size))
        manifest.append(rec.record())
        if j < 2 or (j + 1) % 100 == 0:
            print(group, j + 1, round(time.monotonic() - start, 2), flush=True)
    assert len(manifest) == len({r["id"] for r in manifest}) == n
    if not group.endswith("_support"):
        assert sorted(r["id"] for r in manifest) == [r["id"] for r in manifest]
    if group == "nccd":
        # Table 1 reports 668 for CLASSIFICATION. Section Technical Validation explains the reclassification.
        assert 0 < stat["nonempty"] < n, stat
    for a in arrays.values():
        a.flush()
    del arrays
    info = dict(
        collection=group,
        n=n,
        stat=dict(stat),
        rows=manifest,
        files={k: sha(folder / (k + ".npy")) for k in schema},
    )
    sc.save_new(folder / "raw.json", info)
    print("completed", group, n, dict(stat), flush=True)


def prepare(group, digest, base="inputs", dest="decoded"):
    files = item(base, group, digest)
    if group == "lsu":
        from pavement import ground

        panel(dest, "lsu", ground(files, False), 112)
        panel(dest, "lsu_support", ground(files, True), 64)
        return
    gen, count = {
        "uk": (masonry, 100),
        "nccd": (narrow, 5388),
        "bridge": (bridge, 975),
        "bridge_support": (bridge_train, 64),
    }[group]
    panel(dest, group, gen(files), count)


if __name__ == "__main__":
    prepare(*sys.argv[1:])
