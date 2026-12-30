"""Fix the two provider inventories by archive identifiers alone before screening.
Reads ZIP entry names and checksums only. Use the archived versions in one_sources.json.
"""

import csv, sys, json, zipfile
from pathlib import Path
from retrieve_cohort import check


def roster(root, manifest, out):
    items = []
    for spec in json.loads(Path(manifest).read_bytes()):
        g = spec["collection"]
        path = Path(root) / g / spec["name"]
        assert check(path, spec)
        with zipfile.ZipFile(path) as z:
            files = [name for name in z.namelist() if not name.endswith("/")]
        assert len(files) == len(set(files))
        if g == "concrete":
            pairs = {
                f"image_{i:03d}": (
                    f"Segmentation/Image/image_{i:03d}.jpg",
                    f"Segmentation/Masks/image_{i:03d}.jpg",
                )
                for i in range(1, 380)
            }
        elif g == "distress":
            ids = sorted(
                Path(k).stem for k in files if k.startswith("test/images/") and k.endswith(".jpg")
            )
            assert len(ids) == len(set(ids)) == 231
            assert (
                sorted(
                    Path(k).stem
                    for k in files
                    if k.startswith("test/masks/") and k.endswith(".png")
                )
                == ids
            )
            pairs = {k: ("test/images/" + k + ".jpg", "test/masks/" + k + ".png") for k in ids}
        else:
            raise ValueError(g)
        assert all(f in files for pair in pairs.values() for f in pair)
        for uid, (image, mask) in sorted(pairs.items()):
            items.append(dict(collection=g, uid=uid, image=image, mask=mask))
    assert len(items) == 610
    with Path(out).open("x", encoding="utf8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(items[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(items)


if __name__ == "__main__":
    roster(*sys.argv[1:])
