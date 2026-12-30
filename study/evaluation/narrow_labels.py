"""Verify the two different tasks in NCCD-PF without treating any image as a second test.
Independent count using the label channel, SHA-256 for identity, never image numbering across tasks.
"""

from collections import Counter, defaultdict
from pathlib import Path
import hashlib, sys, zipfile, io, json, csv
import numpy as np
from PIL import Image


def digest(x):
    return hashlib.sha256(x).hexdigest()


def compare(archive, csvpath):
    records = []
    with zipfile.ZipFile(archive) as z:
        root = "NCCD-PF_Dataset/Dataset_for_"
        c = root + "classification/"
        b = root + "semantic_segmentation/"
        lookup = defaultdict(list)
        counts = Counter()
        for name in z.namelist():
            if name.startswith(c) and name.endswith(".jpg"):
                category = Path(name).parent.name
                counts[category] += 1
                lookup[digest(z.read(name))].append(category)
        print("classification", counts, "unique JPEG", len(lookup), flush=True)
        assert counts == {"Cracked": 668, "Uncracked": 4720}
        used = Counter()
        levels = Counter()
        for name in sorted(z.namelist()):
            if name.startswith(b + "Images/") and name.endswith(".jpg"):
                code = digest(z.read(name))
                uid = Path(name).stem
                pos = uid.split("_")[-1]
                with Image.open(io.BytesIO(z.read(b + "Masks/mask_" + pos + ".png"))) as im:
                    raw = np.array(im)
                    assert np.array_equal(raw[..., 0], raw[..., 1]) and np.array_equal(
                        raw[..., 1], raw[..., 2]
                    )
                    a = raw[..., 0]
                    unique = np.unique(a)
                    levels.update(unique.tolist())
                    assert set(unique.tolist()).issubset({0, 255})
                    n = int((a == 255).sum())
                cat = set(lookup.get(code, []))
                used[code] += 1
                records.append(
                    dict(
                        id=uid,
                        sha256=code,
                        foreground=n,
                        classification=next(iter(cat)) if len(cat) == 1 else "unmatched",
                    )
                )
        print(
            "mask levels",
            levels,
            "matched",
            sum(r["classification"] != "unmatched" for r in records),
            flush=True,
        )
        summary = Counter((r["classification"], r["foreground"] > 0) for r in records)
        print("observed", summary, flush=True)
        assert len(records) == 5388
        if not all(r["classification"] != "unmatched" for r in records):
            return 2
        assert used == Counter({k: len(v) for k, v in lookup.items()})
    with open(csvpath, "x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    for c in ("Cracked", "Uncracked"):
        vals = [v["foreground"] for v in records if v["classification"] == c and v["foreground"]]
        print(c, len(vals), float(np.median(vals)) if vals else 0, sum(vals), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(compare(*sys.argv[1:]))
