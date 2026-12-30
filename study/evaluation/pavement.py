"""LSU ground-level access after roster lock. Read the 112 provider test pairs.
Training support reads RGB only. The official manifest also contains statistics
which are not used. Ranks are defined by the UTF-8 image IDs.
"""

import io, zipfile, hashlib, json, sys, csv
from contextlib import ExitStack
from collections import defaultdict
from pathlib import Path
from PIL import Image
import screen_cohort as sc
from ground_split import create, name


def full(file):
    with zipfile.ZipFile(file) as z:
        stream = io.StringIO(z.read("splits/final_split_all_groups.csv").decode("utf-8-sig"))
        cols = ("image_id", "group", "image_path", "mask_path", "split")
        train = [
            {k: name(r[k]) for k in cols}
            for r in csv.DictReader(stream)
            if r["group"] in ("gopro_3ft", "gopro_5ft", "iphone_3ft", "iphone_5ft")
            and r["split"] == "train"
        ]
    assert len(train) == 657
    return sorted(
        train, key=lambda a: hashlib.sha256(("pairs/dec30/" + a["image_id"]).encode()).hexdigest()
    )


def ground(files, training, take=64):
    from decode_locked import binary, get

    f = files["splits.zip"]
    assert sc.sha("ground.json") == get("lock.json")["files"]["ground.json"]
    split = get("ground.json")
    assert create(f) == split
    if training:
        rows = full(f)
        assert rows[:64] == split["support"]
        rows = rows[:take]
    else:
        rows = split["test"]
    with ExitStack() as stack:
        archive = {
            k: stack.enter_context(zipfile.ZipFile(files[name]))
            for k, name in [("gopro", "01_ground_gopro.zip"), ("iphone", "02_ground_iphone.zip")]
        }
        lookup = defaultdict(list)
        for k, z in archive.items():
            for loc in z.namelist():
                path = Path(loc)
                if not loc.endswith("/") and len(path.parts) >= 3:
                    group = path.parts[-3].lower()
                    label = path.parts[-2].lower()
                    if group not in ("gopro_3ft", "gopro_5ft", "iphone_3ft", "iphone_5ft"):
                        continue
                    if label in ("image", "images", "img"):
                        label = "image"
                    elif label in ("masks", "mask", "binary_masks", "binary masks"):
                        label = "mask"
                    else:
                        continue
                    lookup[(group, label, path.name)].append(loc)
        for r in rows:
            code = r["group"]
            platform = code.split("_")[0]
            uid = r["image_id"]
            z = archive[platform]

            def getone(t):
                result = lookup[code, t, r[t + "_path"]]
                if len(result) != 1:
                    raise ValueError(("Expected a unique provider file", code, uid, t, len(result)))
                return result[0]

            image = getone("image")
            if training:
                assert r["split"] == "train"
                with Image.open(io.BytesIO(z.read(image))) as im:
                    rgb = im.convert("RGB")
                yield sc.Input(
                    uid, "lsu_support", rgb, meta=dict(camera=code, file=r["image_path"])
                )
            else:
                assert r["split"] == "test"
                mask = getone("mask")
                yield binary(
                    uid,
                    "lsu",
                    z.read(image),
                    z.read(mask),
                    dict(camera=code, file=r["image_path"], mask=r["mask_path"]),
                )
