"""Account for native mask encodings only, no photographs or model outputs."""

from pathlib import Path
import collections, hashlib, csv, zipfile, json, io
from PIL import Image
import numpy as np


def inspect(path, roster):
    rows = []
    colors = collections.Counter()
    signatures = collections.Counter()
    modes = collections.Counter()
    counts = collections.Counter()
    h = np.zeros((256, 256), np.int64)
    with zipfile.ZipFile(path) as z:
        for r in csv.DictReader(open(roster)):
            if r["collection"] != "distress":
                continue
            raw = z.read(r["mask"])
            im = Image.open(io.BytesIO(raw))
            assert im.format == "PNG"
            tags = sorted(im.info)
            arr = np.asarray(im.convert("RGBA"))
            a, b, c, d = arr.transpose(2, 0, 1)
            gray = bool(np.array_equal(a, b) and np.array_equal(a, c))
            modes[im.mode, tuple(tags), gray, int(d.min()), int(d.max())] += 1
            u = np.bincount(a.ravel(), minlength=256)
            nonbinary = int(u[1:-1].sum())
            hist = np.bincount((a.astype(np.int32) * 256 + d).ravel(), minlength=65536)
            h += hist.reshape(256, 256)
            dominant = np.flatnonzero(u)
            key = "binary" if nonbinary == 0 else "levels"
            counts[(r["uid"][0], key)] += 1
            if not gray:
                for x in im.getcolors(100000) or []:
                    colors[str(x[1])] += x[0]
            rows.append(
                dict(
                    uid=r["uid"],
                    mode=im.mode,
                    tags=tags,
                    grayscale=gray,
                    levels=len(dominant),
                    low=int(a.min()),
                    high=int(a.max()),
                    alpha_min=int(d.min()),
                    alpha_max=int(d.max()),
                    nonbinary=nonbinary,
                    part=hashlib.sha256(raw).hexdigest(),
                )
            )
    print(modes.most_common(10), flush=True)
    print(counts, colors.most_common(15), flush=True)
    print(
        "gray-alpha combos",
        int((h > 0).sum()),
        "interior levels",
        int(h[1:-1].sum()),
        "fraction",
        h[1:-1].sum() / h.sum(),
    )
    print("gray", [(int(i), int(h[i].sum())) for i in np.argsort(-h.sum(1))[:20]])
    print("alpha", [(int(i), int(h[:, i].sum())) for i in np.argsort(-h.sum(0))[:10]])
    print(
        "examples",
        [
            (r["uid"], r["levels"], r["nonbinary"])
            for r in sorted(rows, key=lambda v: -v["nonbinary"])[:6]
        ],
    )
    return dict(
        files=rows,
        total=int(h.sum()),
        intermediate=int(h[1:-1].sum()),
        joint=[[int(i), int(j), int(h[i, j])] for i, j in zip(*h.nonzero())],
    )


if __name__ == "__main__":
    import sys

    data = inspect(*sys.argv[1:3])
    with Path(sys.argv[3]).open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, sort_keys=True, indent=1)
